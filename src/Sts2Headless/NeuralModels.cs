using System.Numerics;
using System.Runtime.CompilerServices;
using System.Text;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.MonsterMoves.Intents;

namespace Sts2Headless;

/// <summary>
/// Pure-C# zero-allocation inference for STS2RAZ2 (single-head) and STS2RAZ3 (multi-head)
/// 736-dim rich combat value networks, with ensemble averaging.
/// </summary>
public sealed class RichAzNetEnsemble
{
    public const int InDim = CombatFeatureExtractor.RICH_DIM; // 736
    public const int OutDim = 3;
    public const int MaxHidden = 256;
    public const int MaxHeads = 64;
    private const int BossOneHotOff = 684;
    private const int BossOneHotDim = 13;
    private const int ActFeatIdx = 697;
    private const int RoomFeatIdx = 699;

    private sealed class Member
    {
        public readonly int H1;
        public readonly int H2;
        public readonly int NumHeads;
        public readonly float[] W1; // [H1 * 736]
        public readonly float[] B1; // [H1]
        public readonly float[] W2; // [H2 * H1]
        public readonly float[] B2; // [H2]
        public readonly float[] W3; // [NumHeads * 3 * H2]
        public readonly float[] B3; // [NumHeads * 3]

        public Member(int h1, int h2, int numHeads, float[] w1, float[] b1, float[] w2, float[] b2, float[] w3, float[] b3)
        {
            H1 = h1;
            H2 = h2;
            NumHeads = numHeads;
            W1 = w1;
            B1 = b1;
            W2 = w2;
            B2 = b2;
            W3 = w3;
            B3 = b3;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public void EvalRaw(ReadOnlySpan<float> feats, out float o0, out float o1, out float o2)
        {
            Span<float> buf1 = stackalloc float[H1];
            Span<float> buf2 = stackalloc float[H2];

            var w1Span = W1.AsSpan();
            for (int j = 0; j < H1; j++)
            {
                float v = NeuralMath.Dot(w1Span.Slice(j * InDim, InDim), feats) + B1[j];
                buf1[j] = v > 0f ? v : 0f;
            }

            var w2Span = W2.AsSpan();
            for (int k = 0; k < H2; k++)
            {
                float v = NeuralMath.Dot(w2Span.Slice(k * H1, H1), buf1) + B2[k];
                buf2[k] = v > 0f ? v : 0f;
            }

            int head = NumHeads <= 1 ? 0 : Math.Min(RichAzHeadIdx(feats), NumHeads - 1);
            int rowBase = head * OutDim;
            int w3Base = rowBase * H2;
            var w3Span = W3.AsSpan();
            o0 = NeuralMath.Dot(w3Span.Slice(w3Base, H2), buf2) + B3[rowBase];
            o1 = NeuralMath.Dot(w3Span.Slice(w3Base + H2, H2), buf2) + B3[rowBase + 1];
            o2 = NeuralMath.Dot(w3Span.Slice(w3Base + 2 * H2, H2), buf2) + B3[rowBase + 2];
        }
    }

    private readonly Member[] _members;

    private RichAzNetEnsemble(Member[] members)
    {
        _members = members;
    }

    public int MemberCount => _members.Length;

    public static RichAzNetEnsemble? LoadFromEnv()
    {
        var raw = Environment.GetEnvironmentVariable("STS2_RICH_AZ_PATH");
        if (string.IsNullOrWhiteSpace(raw))
            return null;

        var parts = raw.Split(new[] { ',', ';' }, StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        var list = new List<Member>(parts.Length);
        foreach (var part in parts)
        {
            if (string.IsNullOrWhiteSpace(part)) continue;
            var resolved = ResolveModelPath(part);
            if (resolved == null)
            {
                Console.Error.WriteLine($"[WARN] RichAzNetEnsemble: file not found: {part}");
                continue;
            }
            list.Add(LoadMember(resolved));
        }

        return list.Count > 0 ? new RichAzNetEnsemble(list.ToArray()) : null;
    }

    private static Member LoadMember(string path)
    {
        using var fs = File.OpenRead(path);
        using var br = new BinaryReader(fs, Encoding.ASCII, leaveOpen: false);

        var magicBytes = br.ReadBytes(8);
        if (magicBytes.Length != 8)
            throw new InvalidDataException($"Truncated RichAzNet header in {path}");
        var magic = Encoding.ASCII.GetString(magicBytes);

        bool isV3;
        if (magic == "STS2RAZ2")
            isV3 = false;
        else if (magic == "STS2RAZ3")
            isV3 = true;
        else
            throw new InvalidDataException($"Invalid RichAzNet magic '{magic}' in {path}");

        int inDim = (int)br.ReadUInt32();
        int h1 = (int)br.ReadUInt32();
        int h2 = (int)br.ReadUInt32();
        int outDim = (int)br.ReadUInt32();
        int numHeads = isV3 ? (int)br.ReadUInt32() : 1;

        if (inDim != InDim || h1 <= 0 || h1 > MaxHidden || h2 <= 0 || h2 > MaxHidden ||
            outDim != OutDim || numHeads <= 0 || numHeads > MaxHeads)
        {
            throw new InvalidDataException(
                $"RichAzNet dimension mismatch in {path}: ({inDim},{h1},{h2},{outDim},heads={numHeads})");
        }

        int headerBytes = isV3 ? 28 : 24;
        int totalOut = numHeads * outDim;
        long expectedFloats = (long)h1 * inDim + h1 + (long)h2 * h1 + h2 + (long)totalOut * h2 + totalOut;
        long expectedBytes = headerBytes + expectedFloats * 4L;
        if (fs.Length != expectedBytes)
        {
            throw new InvalidDataException(
                $"RichAzNet size mismatch in {path}: expected {expectedBytes} bytes, got {fs.Length}");
        }

        var w1 = ReadFloatArray(br, h1 * inDim);
        var b1 = ReadFloatArray(br, h1);
        var w2 = ReadFloatArray(br, h2 * h1);
        var b2 = ReadFloatArray(br, h2);
        var w3 = ReadFloatArray(br, totalOut * h2);
        var b3 = ReadFloatArray(br, totalOut);

        return new Member(h1, h2, numHeads, w1, b1, w2, b2, w3, b3);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int RichAzHeadIdx(ReadOnlySpan<float> feats)
    {
        float room = feats[RoomFeatIdx]; // room_code / 2.0: 0.0=Monster, 0.5=Elite, 1.0=Boss
        if (room >= 0.75f)
        {
            int bestB = 0;
            float bestV = 0.5f;
            for (int b = 1; b < BossOneHotDim; b++)
            {
                float v = feats[BossOneHotOff + b];
                if (v > bestV)
                {
                    bestV = v;
                    bestB = b;
                }
            }
            return bestB;
        }
        if (room >= 0.25f)
        {
            float act = feats[ActFeatIdx]; // act / 3.0
            if (act >= 0.8125f) return 15;
            if (act >= 0.5f) return 14;
            return 13;
        }
        return 0;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public (float CombatWinProb, float HpDeltaScaled, float RunWinProb) Eval(ReadOnlySpan<float> feats)
    {
        if (feats.Length < InDim || _members.Length == 0)
            return (0.5f, 0f, 0.5f);

        float sumC = 0f, sumH = 0f, sumR = 0f;
        for (int i = 0; i < _members.Length; i++)
        {
            _members[i].EvalRaw(feats, out float o0, out float o1, out float o2);
            sumC += float.IsFinite(o0) ? NeuralMath.Sigmoid(o0) : 0.5f;
            sumH += float.IsFinite(o1) ? Math.Clamp(o1, -5f, 3f) : 0f;
            sumR += float.IsFinite(o2) ? NeuralMath.Sigmoid(o2) : 0.5f;
        }

        float inv = 1f / _members.Length;
        return (sumC * inv, Math.Clamp(sumH * inv, -5f, 3f), sumR * inv);
    }

    internal static float[] ReadFloatArray(BinaryReader br, int count)
    {
        var arr = new float[count];
        for (int i = 0; i < count; i++)
        {
            float v = br.ReadSingle();
            arr[i] = float.IsFinite(v) ? v : 0f;
        }
        return arr;
    }

    internal static string? ResolveModelPath(string path)
    {
        if (File.Exists(path)) return path;
        var baseDir = AppContext.BaseDirectory;
        var candidate = Path.Combine(baseDir, path);
        if (File.Exists(candidate)) return candidate;
        // Walk up to 5 parent dirs (e.g. bin/Release/net9.0 -> repo root)
        var dir = new DirectoryInfo(baseDir);
        for (int i = 0; i < 5 && dir != null; i++)
        {
            var c = Path.Combine(dir.FullName, path);
            if (File.Exists(c)) return c;
            dir = dir.Parent;
        }
        return null;
    }
}

/// <summary>
/// Pure-C# zero-allocation inference for STS2AZ01 factored policy + value MLP.
/// </summary>
public sealed class InRustAzNet
{
    public const int ObsDim = CombatFeatureExtractor.OBS_DIM; // 96
    public const int ActDim = CombatFeatureExtractor.ACT_DIM; // 32
    public const int ValOutDim = 3;
    public const int MaxHiddenDim = 256;
    private const int HeaderBytes = 32;

    public int HiddenDim { get; }

    private readonly float[] _polW1Obs; // [HiddenDim * 96]
    private readonly float[] _polW1Act; // [HiddenDim * 32]
    private readonly float[] _polB1;    // [HiddenDim]
    private readonly float[] _polW2;    // [HiddenDim]
    private readonly float _polB2;

    private readonly float[] _valW1;    // [HiddenDim * 96]
    private readonly float[] _valB1;    // [HiddenDim]
    private readonly float[] _valW2;    // [3 * HiddenDim]
    private readonly float[] _valB2;    // [3]

    private InRustAzNet(
        int hiddenDim,
        float[] polW1Obs, float[] polW1Act, float[] polB1, float[] polW2, float polB2,
        float[] valW1, float[] valB1, float[] valW2, float[] valB2)
    {
        HiddenDim = hiddenDim;
        _polW1Obs = polW1Obs;
        _polW1Act = polW1Act;
        _polB1 = polB1;
        _polW2 = polW2;
        _polB2 = polB2;
        _valW1 = valW1;
        _valB1 = valB1;
        _valW2 = valW2;
        _valB2 = valB2;
    }

    public static InRustAzNet? LoadFromEnv()
    {
        var raw = Environment.GetEnvironmentVariable("STS2_IN_RUST_AZ_PATH");
        if (string.IsNullOrWhiteSpace(raw))
            return null;

        var resolved = RichAzNetEnsemble.ResolveModelPath(raw.Trim());
        if (resolved == null)
        {
            Console.Error.WriteLine($"[WARN] InRustAzNet: file not found: {raw}");
            return null;
        }
        return LoadFromFile(resolved);
    }

    public static InRustAzNet LoadFromFile(string path)
    {
        using var fs = File.OpenRead(path);
        using var br = new BinaryReader(fs, Encoding.ASCII, leaveOpen: false);

        var magicBytes = br.ReadBytes(8);
        if (magicBytes.Length != 8 || Encoding.ASCII.GetString(magicBytes) != "STS2AZ01")
            throw new InvalidDataException($"Invalid InRustAzNet magic in {path} (expected STS2AZ01)");

        int obsDim = (int)br.ReadUInt32();
        int actDim = (int)br.ReadUInt32();
        int hiddenDim = (int)br.ReadUInt32();
        int valOutDim = (int)br.ReadUInt32();
        _ = br.ReadUInt32(); // flags
        _ = br.ReadUInt32(); // reserved

        if (obsDim != ObsDim || actDim != ActDim || hiddenDim <= 0 || hiddenDim > MaxHiddenDim || valOutDim != ValOutDim)
            throw new InvalidDataException($"InRustAzNet dimension mismatch in {path}: ({obsDim},{actDim},{hiddenDim},{valOutDim})");

        long expectedFloats =
            (long)hiddenDim * ObsDim +
            (long)hiddenDim * ActDim +
            hiddenDim +
            hiddenDim +
            1 +
            (long)hiddenDim * ObsDim +
            hiddenDim +
            (long)ValOutDim * hiddenDim +
            ValOutDim;
        long expectedBytes = HeaderBytes + expectedFloats * 4L;
        if (fs.Length != expectedBytes)
            throw new InvalidDataException($"InRustAzNet size mismatch in {path}: expected {expectedBytes}, got {fs.Length}");

        var polW1Obs = RichAzNetEnsemble.ReadFloatArray(br, hiddenDim * ObsDim);
        var polW1Act = RichAzNetEnsemble.ReadFloatArray(br, hiddenDim * ActDim);
        var polB1 = RichAzNetEnsemble.ReadFloatArray(br, hiddenDim);
        var polW2 = RichAzNetEnsemble.ReadFloatArray(br, hiddenDim);
        float polB2 = br.ReadSingle();
        if (!float.IsFinite(polB2)) polB2 = 0f;

        var valW1 = RichAzNetEnsemble.ReadFloatArray(br, hiddenDim * ObsDim);
        var valB1 = RichAzNetEnsemble.ReadFloatArray(br, hiddenDim);
        var valW2 = RichAzNetEnsemble.ReadFloatArray(br, ValOutDim * hiddenDim);
        var valB2 = RichAzNetEnsemble.ReadFloatArray(br, ValOutDim);

        return new InRustAzNet(hiddenDim, polW1Obs, polW1Act, polB1, polW2, polB2, valW1, valB1, valW2, valB2);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void ComputeObsHidden(ReadOnlySpan<float> obs96, Span<float> hObs)
    {
        var wSpan = _polW1Obs.AsSpan();
        int hd = HiddenDim;
        for (int j = 0; j < hd; j++)
        {
            hObs[j] = NeuralMath.Dot(wSpan.Slice(j * ObsDim, ObsDim), obs96) + _polB1[j];
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float ScoreAction(ReadOnlySpan<float> hObs, ReadOnlySpan<float> act32)
    {
        var wActSpan = _polW1Act.AsSpan();
        int hd = HiddenDim;
        float score = _polB2;
        for (int k = 0; k < hd; k++)
        {
            float pre = hObs[k] + NeuralMath.Dot(wActSpan.Slice(k * ActDim, ActDim), act32);
            if (pre > 0f)
                score += _polW2[k] * pre;
        }
        return score;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public (float CombatWinProb, float PredHpDelta, float RunWinProb) EvalValue(ReadOnlySpan<float> obs96)
    {
        int hd = HiddenDim;
        Span<float> h = stackalloc float[hd];
        var w1 = _valW1.AsSpan();
        for (int j = 0; j < hd; j++)
        {
            float v = NeuralMath.Dot(w1.Slice(j * ObsDim, ObsDim), obs96) + _valB1[j];
            h[j] = v > 0f ? v : 0f;
        }
        var w2 = _valW2.AsSpan();
        float winLogit = NeuralMath.Dot(w2.Slice(0, hd), h) + _valB2[0];
        float hpScaled = NeuralMath.Dot(w2.Slice(hd, hd), h) + _valB2[1];
        float runLogit = NeuralMath.Dot(w2.Slice(2 * hd, hd), h) + _valB2[2];
        return (
            NeuralMath.Sigmoid(winLogit),
            Math.Clamp(hpScaled * 30f, -80f, 30f),
            NeuralMath.Sigmoid(runLogit));
    }
}

internal static class NeuralMath
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Sigmoid(float x)
    {
        if (x >= 0f)
        {
            float z = MathF.Exp(-x);
            return 1f / (1f + z);
        }
        else
        {
            float z = MathF.Exp(x);
            return z / (1f + z);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        int n = Math.Min(a.Length, b.Length);
        int i = 0;
        float acc = 0f;

        if (Vector.IsHardwareAccelerated && n >= Vector<float>.Count)
        {
            int vCount = Vector<float>.Count;
            var vSum = Vector<float>.Zero;
            int limit = n - vCount;
            for (; i <= limit; i += vCount)
            {
                vSum += new Vector<float>(a.Slice(i, vCount)) * new Vector<float>(b.Slice(i, vCount));
            }
            acc = Vector.Sum(vSum);
        }

        for (; i < n; i++)
            acc += a[i] * b[i];

        return acc;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Clip(float v, float lo, float hi) => v < lo ? lo : (v > hi ? hi : v);
}

/// <summary>
/// Zero-dependency C# parity feature extractor matching rust_sim's
/// extract_az_features (96-dim obs, 32-dim action) and extract_rich_combat_features (736-dim).
/// </summary>
public static class CombatFeatureExtractor
{
    public const int OBS_DIM = 96;
    public const int ACT_DIM = 32;
    public const int RICH_DIM = 736;

    private const int RichEnemySlots = 5;
    private const int RichEnemyStride = 24;
    private const int RichOrbSlots = 10;
    private const int RichOrbStride = 6;
    private const int RichPileCardDim = 116;
    private const int RichRelicBits = 60;
    private const int RichBossOneHotDim = 13;

    private const int RichOffEnemies = 96;
    private const int RichOffOrbs = 216;
    private const int RichOffHandIds = 276;
    private const int RichOffDrawIds = 392;
    private const int RichOffDiscardIds = 508;
    private const int RichOffRelics = 624;
    private const int RichOffBossCtx = 684;
    private const int RichOffPotions = 700;
    private const int RichOffExtraPowers = 712;

    // Exact card_id 0..115 matching rust_sim/src/cards.rs
    private static readonly Dictionary<string, int> CardIdMap = new(StringComparer.OrdinalIgnoreCase)
    {
        ["NOOP"] = 0,
        ["ADAPTIVE_STRIKE"] = 1,
        ["ALL_FOR_ONE"] = 2,
        ["BALL_LIGHTNING"] = 3,
        ["BARRAGE"] = 4,
        ["BEAM_CELL"] = 5,
        ["BIASED_COGNITION"] = 6,
        ["BOOST_AWAY"] = 7,
        ["BOOT_SEQUENCE"] = 8,
        ["BUFFER"] = 9,
        ["BULK_UP"] = 10,
        ["CAPACITOR"] = 11,
        ["CHAOS"] = 12,
        ["CHARGE_BATTERY"] = 13,
        ["CHILL"] = 14,
        ["CLAW"] = 15,
        ["COLD_SNAP"] = 16,
        ["COMPACT"] = 17,
        ["COMPILE_DRIVER"] = 18,
        ["CONSUMING_SHADOW"] = 19,
        ["COOLANT"] = 20,
        ["COOLHEADED"] = 21,
        ["CREATIVE_AI"] = 22,
        ["DARKNESS"] = 23,
        ["DEFEND_DEFECT"] = 24,
        ["DEFRAGMENT"] = 25,
        ["DOUBLE_ENERGY"] = 26,
        ["DUALCAST"] = 27,
        ["ECHO_FORM"] = 28,
        ["ENERGY_SURGE"] = 29,
        ["FERAL"] = 30,
        ["FIGHT_THROUGH"] = 31,
        ["FLAK_CANNON"] = 32,
        ["FOCUSED_STRIKE"] = 33,
        ["FTL"] = 34,
        ["FUSION"] = 35,
        ["GENETIC_ALGORITHM"] = 36,
        ["GLACIER"] = 37,
        ["GLASSWORK"] = 38,
        ["GO_FOR_THE_EYES"] = 39,
        ["GUNK_UP"] = 40,
        ["HAILSTORM"] = 41,
        ["HELIX_DRILL"] = 42,
        ["HIBERNATE"] = 43,
        ["HOLOGRAM"] = 44,
        ["HOTFIX"] = 45,
        ["HYPERBEAM"] = 46,
        ["ICE_LANCE"] = 47,
        ["IGNITION"] = 48,
        ["IMITATION_LEARNING"] = 49,
        ["ITERATION"] = 50,
        ["LEAP"] = 51,
        ["LIGHTNING_ROD"] = 52,
        ["LOOP"] = 53,
        ["MACHINE_LEARNING"] = 54,
        ["METEOR_STRIKE"] = 55,
        ["MODDED"] = 56,
        ["MOMENTUM_STRIKE"] = 57,
        ["MULTI_CAST"] = 58,
        ["NULL"] = 59,
        ["ONE_FOR_ALL"] = 60,
        ["OVERCLOCK"] = 61,
        ["QUADCAST"] = 62,
        ["RAINBOW"] = 63,
        ["REBOOT"] = 64,
        ["REFRACT"] = 65,
        ["ROCKET_PUNCH"] = 66,
        ["SCAVENGE"] = 67,
        ["SCRAPE"] = 68,
        ["SHADOW_SHIELD"] = 69,
        ["SHATTER"] = 70,
        ["SIGNAL_BOOST"] = 71,
        ["SKIM"] = 72,
        ["SMOKESTACK"] = 73,
        ["SPINNER"] = 74,
        ["STORM"] = 75,
        ["STRIKE_DEFECT"] = 76,
        ["SUBROUTINE"] = 77,
        ["SUNDER"] = 78,
        ["SUPERCRITICAL"] = 79,
        ["SWEEPING_BEAM"] = 80,
        ["SYNCHRONIZE"] = 81,
        ["SYNTHESIS"] = 82,
        ["TEMPEST"] = 83,
        ["TESLA_COIL"] = 84,
        ["THUNDER"] = 85,
        ["TRASH_TO_TREASURE"] = 86,
        ["TURBO"] = 87,
        ["UPROAR"] = 88,
        ["VOLTAIC"] = 89,
        ["WHITE_NOISE"] = 90,
        ["ZAP"] = 91,
        ["ASCENDERS_BANE"] = 92,
        ["FRANTIC_ESCAPE"] = 93,
        ["WOUND"] = 94,
        ["BURN"] = 95,
        ["WITHER"] = 96,
        ["DAZED"] = 97,
        ["VOID"] = 98,
        ["SLIMED"] = 99,
        ["INFECTION"] = 100,
        ["TOXIC"] = 101,
        ["DECAY"] = 102,
        ["DOUBT"] = 103,
        ["INJURY"] = 104,
        ["NORMALITY"] = 105,
        ["REGRET"] = 106,
        ["RELAX"] = 107,
        ["CLUMSY"] = 108,
        ["VOLLEY"] = 109,
        ["ENTROPY"] = 110,
        ["FUEL"] = 111,
        ["SHOCKWAVE"] = 112,
        ["BLIND"] = 113,
        ["TRIP"] = 114,
        ["BRIGHTEST_FLAME"] = 115,
        ["APOTHEOSIS"] = 116,
        ["ADRENALINE"] = 117,
        ["DARK_SHACKLES"] = 118,
        ["EQUILIBRIUM"] = 119,
        ["SHRUG_IT_OFF"] = 120,
        ["THINKING_AHEAD"] = 121,
        ["BECKON"] = 122,
    };

    // Exact static card metadata matching rust_sim/src/cards.rs CARD_TABLE (0..122).
    // Flags: 0x001=StrikeTag, 0x002=Focus, 0x004=CoreScaling, 0x008=OrbSlots, 0x010=Aoe,
    //        0x020=ChillPerEnemy, 0x040=Rainbow, 0x080=StatusCreator, 0x100=Draw, 0x200=Energy
    private readonly struct CardMeta
    {
        public readonly byte Type; // 0=Attack, 1=Skill, 2=Power, 3=Status, 4=Curse
        public readonly byte Orb;  // 0=None, 1=Lightning, 2=Frost, 3=Dark, 4=Plasma, 5=Glass
        public readonly short Dmg;
        public readonly short DmgU;
        public readonly short Blk;
        public readonly short BlkU;
        public readonly ushort Flags;

        public CardMeta(byte type, byte orb, short dmg, short dmgU, short blk, short blkU, ushort flags)
        {
            Type = type; Orb = orb; Dmg = dmg; DmgU = dmgU; Blk = blk; BlkU = blkU; Flags = flags;
        }
    }

    private static readonly CardMeta[] CardMetaTable =
    {
        /*   0 NOOP                */ new(3, 0,  0,  0,  0,  0, 0x000),
        /*   1 ADAPTIVE_STRIKE     */ new(0, 0, 18, 23,  0,  0, 0x001),
        /*   2 ALL_FOR_ONE         */ new(0, 0, 10, 14,  0,  0, 0x000),
        /*   3 BALL_LIGHTNING      */ new(0, 1,  7, 10,  0,  0, 0x000),
        /*   4 BARRAGE             */ new(0, 0,  5,  7,  0,  0, 0x000),
        /*   5 BEAM_CELL           */ new(0, 0,  3,  4,  0,  0, 0x000),
        /*   6 BIASED_COGNITION    */ new(2, 0,  0,  0,  0,  0, 0x006),
        /*   7 BOOST_AWAY          */ new(1, 0,  0,  0,  6,  9, 0x080),
        /*   8 BOOT_SEQUENCE       */ new(1, 0,  0,  0, 10, 13, 0x000),
        /*   9 BUFFER              */ new(2, 0,  0,  0,  0,  0, 0x004),
        /*  10 BULK_UP             */ new(2, 0,  0,  0,  0,  0, 0x000),
        /*  11 CAPACITOR           */ new(2, 0,  0,  0,  0,  0, 0x00C),
        /*  12 CHAOS               */ new(1, 0,  0,  0,  0,  0, 0x000),
        /*  13 CHARGE_BATTERY      */ new(1, 0,  0,  0,  7, 10, 0x200),
        /*  14 CHILL               */ new(1, 2,  0,  0,  0,  0, 0x020),
        /*  15 CLAW                */ new(0, 0,  3,  4,  0,  0, 0x000),
        /*  16 COLD_SNAP           */ new(0, 2,  6,  9,  0,  0, 0x000),
        /*  17 COMPACT             */ new(1, 0,  0,  0,  6,  7, 0x000),
        /*  18 COMPILE_DRIVER      */ new(0, 0,  7, 10,  0,  0, 0x100),
        /*  19 CONSUMING_SHADOW    */ new(2, 3,  0,  0,  0,  0, 0x000),
        /*  20 COOLANT             */ new(2, 0,  0,  0,  0,  0, 0x004),
        /*  21 COOLHEADED          */ new(1, 2,  0,  0,  0,  0, 0x100),
        /*  22 CREATIVE_AI         */ new(2, 0,  0,  0,  0,  0, 0x000),
        /*  23 DARKNESS            */ new(1, 3,  0,  0,  0,  0, 0x000),
        /*  24 DEFEND_DEFECT       */ new(1, 0,  0,  0,  5,  8, 0x000),
        /*  25 DEFRAGMENT          */ new(2, 0,  0,  0,  0,  0, 0x006),
        /*  26 DOUBLE_ENERGY       */ new(1, 0,  0,  0,  0,  0, 0x200),
        /*  27 DUALCAST            */ new(1, 0,  0,  0,  0,  0, 0x000),
        /*  28 ECHO_FORM           */ new(2, 0,  0,  0,  0,  0, 0x004),
        /*  29 ENERGY_SURGE        */ new(1, 0,  0,  0,  0,  0, 0x200),
        /*  30 FERAL               */ new(2, 0,  0,  0,  0,  0, 0x000),
        /*  31 FIGHT_THROUGH       */ new(1, 0,  0,  0, 13, 17, 0x080),
        /*  32 FLAK_CANNON         */ new(0, 0,  8, 11,  0,  0, 0x000),
        /*  33 FOCUSED_STRIKE      */ new(0, 0,  9, 11,  0,  0, 0x007),
        /*  34 FTL                 */ new(0, 0,  5,  6,  0,  0, 0x100),
        /*  35 FUSION              */ new(1, 4,  0,  0,  0,  0, 0x000),
        /*  36 GENETIC_ALGORITHM   */ new(1, 0,  0,  0,  1,  1, 0x000),
        /*  37 GLACIER             */ new(1, 2,  0,  0,  6,  9, 0x000),
        /*  38 GLASSWORK           */ new(1, 5,  0,  0,  5,  8, 0x000),
        /*  39 GO_FOR_THE_EYES     */ new(0, 0,  3,  4,  0,  0, 0x000),
        /*  40 GUNK_UP             */ new(0, 0,  4,  5,  0,  0, 0x080),
        /*  41 HAILSTORM           */ new(2, 0,  0,  0,  0,  0, 0x000),
        /*  42 HELIX_DRILL         */ new(0, 0,  3,  5,  0,  0, 0x000),
        /*  43 HIBERNATE           */ new(1, 2,  0,  0,  0,  0, 0x000),
        /*  44 HOLOGRAM            */ new(1, 0,  0,  0,  3,  5, 0x000),
        /*  45 HOTFIX              */ new(1, 0,  0,  0,  0,  0, 0x006),
        /*  46 HYPERBEAM           */ new(0, 0, 24, 30,  0,  0, 0x010),
        /*  47 ICE_LANCE           */ new(0, 2, 19, 24,  0,  0, 0x000),
        /*  48 IGNITION            */ new(1, 4,  0,  0,  0,  0, 0x000),
        /*  49 IMITATION_LEARNING  */ new(1, 0,  0,  0,  0,  0, 0x000),
        /*  50 ITERATION           */ new(2, 0,  0,  0,  0,  0, 0x000),
        /*  51 LEAP                */ new(1, 0,  0,  0,  9, 12, 0x000),
        /*  52 LIGHTNING_ROD       */ new(1, 0,  0,  0,  4,  7, 0x000),
        /*  53 LOOP                */ new(2, 0,  0,  0,  0,  0, 0x004),
        /*  54 MACHINE_LEARNING    */ new(2, 0,  0,  0,  0,  0, 0x000),
        /*  55 METEOR_STRIKE       */ new(0, 4, 24, 30,  0,  0, 0x001),
        /*  56 MODDED              */ new(1, 0,  0,  0,  0,  0, 0x108),
        /*  57 MOMENTUM_STRIKE     */ new(0, 0, 11, 15,  0,  0, 0x001),
        /*  58 MULTI_CAST          */ new(1, 0,  0,  0,  0,  0, 0x000),
        /*  59 NULL                */ new(0, 3, 10, 13,  0,  0, 0x000),
        /*  60 ONE_FOR_ALL         */ new(2, 0,  0,  0,  0,  0, 0x000),
        /*  61 OVERCLOCK           */ new(1, 0,  0,  0,  0,  0, 0x180),
        /*  62 QUADCAST            */ new(1, 0,  0,  0,  0,  0, 0x000),
        /*  63 RAINBOW             */ new(1, 0,  0,  0,  0,  0, 0x040),
        /*  64 REBOOT              */ new(1, 0,  0,  0,  0,  0, 0x100),
        /*  65 REFRACT             */ new(0, 5, 10, 13,  0,  0, 0x000),
        /*  66 ROCKET_PUNCH        */ new(0, 0, 13, 14,  0,  0, 0x100),
        /*  67 SCAVENGE            */ new(1, 0,  0,  0,  0,  0, 0x200),
        /*  68 SCRAPE              */ new(0, 0,  7, 10,  0,  0, 0x100),
        /*  69 SHADOW_SHIELD       */ new(1, 3,  0,  0, 11, 15, 0x000),
        /*  70 SHATTER             */ new(0, 0,  7, 11,  0,  0, 0x010),
        /*  71 SIGNAL_BOOST        */ new(1, 0,  0,  0,  0,  0, 0x000),
        /*  72 SKIM                */ new(1, 0,  0,  0,  0,  0, 0x100),
        /*  73 SMOKESTACK          */ new(2, 0,  0,  0,  0,  0, 0x000),
        /*  74 SPINNER             */ new(2, 5,  0,  0,  0,  0, 0x000),
        /*  75 STORM               */ new(2, 0,  0,  0,  0,  0, 0x000),
        /*  76 STRIKE_DEFECT       */ new(0, 0,  6,  9,  0,  0, 0x001),
        /*  77 SUBROUTINE          */ new(2, 0,  0,  0,  0,  0, 0x000),
        /*  78 SUNDER              */ new(0, 0, 26, 34,  0,  0, 0x000),
        /*  79 SUPERCRITICAL       */ new(1, 0,  0,  0,  0,  0, 0x200),
        /*  80 SWEEPING_BEAM       */ new(0, 0,  6,  9,  0,  0, 0x110),
        /*  81 SYNCHRONIZE         */ new(1, 0,  0,  0,  0,  0, 0x000),
        /*  82 SYNTHESIS           */ new(0, 0, 14, 20,  0,  0, 0x000),
        /*  83 TEMPEST             */ new(1, 1,  0,  0,  0,  0, 0x000),
        /*  84 TESLA_COIL          */ new(0, 0,  3,  4,  0,  0, 0x000),
        /*  85 THUNDER             */ new(2, 0,  0,  0,  0,  0, 0x000),
        /*  86 TRASH_TO_TREASURE   */ new(2, 0,  0,  0,  0,  0, 0x000),
        /*  87 TURBO               */ new(1, 0,  0,  0,  0,  0, 0x280),
        /*  88 UPROAR              */ new(0, 0,  6,  8,  0,  0, 0x000),
        /*  89 VOLTAIC             */ new(1, 0,  0,  0,  0,  0, 0x000),
        /*  90 WHITE_NOISE         */ new(1, 0,  0,  0,  0,  0, 0x000),
        /*  91 ZAP                 */ new(1, 1,  0,  0,  0,  0, 0x000),
        /*  92 ASCENDERS_BANE      */ new(4, 0,  0,  0,  0,  0, 0x000),
        /*  93 FRANTIC_ESCAPE      */ new(3, 0,  0,  0,  0,  0, 0x000),
        /*  94 WOUND               */ new(3, 0,  0,  0,  0,  0, 0x000),
        /*  95 BURN                */ new(3, 0,  0,  0,  0,  0, 0x000),
        /*  96 WITHER              */ new(3, 0,  0,  0,  0,  0, 0x000),
        /*  97 DAZED               */ new(3, 0,  0,  0,  0,  0, 0x000),
        /*  98 VOID                */ new(3, 0,  0,  0,  0,  0, 0x000),
        /*  99 SLIMED              */ new(3, 0,  0,  0,  0,  0, 0x100),
        /* 100 INFECTION           */ new(3, 0,  0,  0,  0,  0, 0x000),
        /* 101 TOXIC               */ new(3, 0,  0,  0,  0,  0, 0x000),
        /* 102 DECAY               */ new(4, 0,  0,  0,  0,  0, 0x000),
        /* 103 DOUBT               */ new(4, 0,  0,  0,  0,  0, 0x000),
        /* 104 INJURY              */ new(4, 0,  0,  0,  0,  0, 0x000),
        /* 105 NORMALITY           */ new(4, 0,  0,  0,  0,  0, 0x000),
        /* 106 REGRET              */ new(4, 0,  0,  0,  0,  0, 0x000),
        /* 107 RELAX               */ new(1, 0,  0,  0, 16, 18, 0x200),
        /* 108 CLUMSY              */ new(4, 0,  0,  0,  0,  0, 0x000),
        /* 109 VOLLEY              */ new(0, 0, 10, 14,  0,  0, 0x000),
        /* 110 ENTROPY             */ new(2, 0,  0,  0,  0,  0, 0x000),
        /* 111 FUEL                */ new(1, 0,  0,  0,  0,  0, 0x200),
        /* 112 SHOCKWAVE           */ new(1, 0,  0,  0,  0,  0, 0x010),
        /* 113 BLIND               */ new(1, 0,  0,  0,  0,  0, 0x000),
        /* 114 TRIP                */ new(1, 0,  0,  0,  0,  0, 0x000),
        /* 115 BRIGHTEST_FLAME     */ new(1, 0,  0,  0,  0,  0, 0x300),
        /* 116 APOTHEOSIS          */ new(1, 0,  0,  0,  0,  0, 0x000),
        /* 117 ADRENALINE          */ new(1, 0,  0,  0,  0,  0, 0x300),
        /* 118 DARK_SHACKLES       */ new(1, 0,  0,  0,  0,  0, 0x000),
        /* 119 EQUILIBRIUM         */ new(1, 0,  0,  0, 13, 16, 0x000),
        /* 120 SHRUG_IT_OFF        */ new(1, 0,  0,  0,  8, 11, 0x100),
        /* 121 THINKING_AHEAD      */ new(1, 0,  0,  0,  0,  0, 0x100),
        /* 122 BECKON              */ new(3, 0,  0,  0,  0,  0, 0x000),
    };

    // Exact card_base_tier 0..122 matching rust_sim/src/run_sim.rs::CARD_META[cid].tier
    private static readonly float[] CardBaseTierTable =
    {
        0.0f, 7.4f, 6.5f, 8.7f, 7.4f, 6.8f, 9.8f, 5.6f, 6.6f, 9.8f,
        2.4f, 8.4f, 6.6f, 8.2f, 8.6f, 3.5f, 8.5f, 6.8f, 6.3f, 8.4f,
        9.2f, 8.9f, 7.8f, 6.4f, 1.5f, 9.9f, 8.0f, 5.0f, 9.7f, 6.6f,
        6.2f, 6.4f, 7.8f, 6.4f, 5.6f, 8.8f, 8.5f, 9.8f, 7.0f, 9.1f,
        4.5f, 9.2f, 7.0f, 7.4f, 8.8f, 3.8f, 5.0f, 6.2f, 1.0f, 1.0f,
        6.2f, 5.0f, 8.3f, 9.0f, 4.8f, 6.0f, 8.1f, 5.4f, 8.0f, 7.4f,
        5.6f, 7.1f, 8.8f, 7.0f, 4.8f, 8.1f, 6.5f, 6.8f, 3.6f, 7.9f,
        9.4f, 6.2f, 5.5f, 6.0f, 8.9f, 7.6f, 1.0f, 6.3f, 8.6f, 9.0f,
        7.8f, 6.2f, 8.1f, 7.2f, 7.6f, 8.6f, 7.0f, 8.1f, 5.8f, 8.2f,
        7.7f, 4.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 6.5f, 0.0f, 0.0f, 0.0f, 8.0f, 9.8f, 8.8f, 8.2f, 8.4f,
        7.4f, 7.6f, 0.0f,
    };

    // Exact RelicFlags bit indices 0..59 matching rust_sim/src/types.rs
    private static readonly Dictionary<string, int> RelicBitMap = new(StringComparer.OrdinalIgnoreCase)
    {
        ["ORICHALCUM"] = 0,
        ["TUNGSTEN_ROD"] = 1,
        ["ICE_CREAM"] = 2,
        ["MUMMIFIED_HAND"] = 3,
        ["ART_OF_WAR"] = 4,
        ["ORNAMENTAL_FAN"] = 5,
        ["KUNAI"] = 6,
        ["SHURIKEN"] = 7,
        ["LETTER_OPENER"] = 8,
        ["PEN_NIB"] = 9,
        ["ANCHOR"] = 10,
        ["HORN_CLEAT"] = 11,
        ["DATA_DISK"] = 12,
        ["RUNIC_CAPACITOR"] = 13,
        ["GOLD_PLATED_CABLES"] = 14,
        ["CAPTAINS_WHEEL"] = 15,
        ["CRACKED_CORE"] = 16,
        ["FROZEN_CORE"] = 17,
        ["SYMBIOTIC_VIRUS"] = 18,
        ["TORII"] = 19,
        ["ODDLY_SMOOTH_STONE"] = 20,
        ["VAJRA"] = 21,
        ["BAG_OF_PREPARATION"] = 22,
        ["LANTERN"] = 23,
        ["CALIPERS"] = 24,
        ["VAMBRACE"] = 25,
        ["TUNING_FORK"] = 26,
        ["PARRYING_SHIELD"] = 27,
        ["BRONZE_SCALES"] = 28,
        ["PERMAFROST"] = 29,
        ["INFUSED_CORE"] = 30,
        ["GORGET"] = 31,
        ["RIPPLE_BASIN"] = 32,
        ["STRIKE_DUMMY"] = 33,
        ["CANDELABRA"] = 34,
        ["PAELS_FLESH"] = 35,
        ["STURDY_CLAMP"] = 36,
        ["INTIMIDATING_HELMET"] = 37,
        ["PAELS_TEARS"] = 38,
        ["GREMLIN_HORN"] = 39,
        ["AKABEKO"] = 40,
        ["MINIATURE_CANNON"] = 41,
        ["BEATING_REMNANT"] = 42,
        ["KUSARIGAMA"] = 43,
        ["NUNCHAKU"] = 44,
        ["RUNIC_PYRAMID"] = 45,
        ["CHANDELIER"] = 46,
        ["EMOTION_CHIP"] = 47,
        ["MERCURY_HOURGLASS"] = 48,
        ["STONE_CALENDAR"] = 49,
        ["SPARKLING_ROUGE"] = 50,
        ["HAPPY_FLOWER"] = 51,
        ["LIZARD_TAIL"] = 52,
        ["PAELS_LEGION"] = 53,
        ["FAIRY_IN_A_BOTTLE"] = 54,
        ["SAI"] = 55,
        ["CLOAK_CLASP"] = 56,
        ["MEAT_ON_THE_BONE"] = 57,
        ["RAZOR_TOOTH"] = 58,
        ["CHEMICAL_X"] = 59,
        ["POCKETWATCH"] = 60,
        ["CENTENNIAL_PUZZLE"] = 61,
        ["FESTIVE_POPPER"] = 62,
    };

    private static int ClassifyPotionBucket(string entry)
    {
        var e = entry.ToUpperInvariant();
        if (e.Contains("FOCUS_POTION")) return 1;
        if (e.Contains("POTION_OF_CAPACITY")) return 2;
        if (e.Contains("BLOCK_POTION") || e.Contains("DEXTERITY_POTION") || e.Contains("FORTIFIER") ||
            e.Contains("HEART_OF_IRON") || e.Contains("LUCKY_TONIC") || e.Contains("SHIP_IN_A_BOTTLE") ||
            e.Contains("SPEED_POTION")) return 3;
        if (e.Contains("FRUIT_JUICE") || e.Contains("REGEN_POTION")) return 4;
        if (e.Contains("ESSENCE_OF_DARKNESS") || e.Contains("ATTACK_POTION") || e.Contains("EXPLOSIVE_AMPOULE") ||
            e.Contains("FIRE_POTION") || e.Contains("FLEX_POTION") || e.Contains("FYSH_OIL") ||
            e.Contains("GIGANTIFICATION") || e.Contains("LIQUID_BRONZE") || e.Contains("MAZALETH") ||
            e.Contains("POWDERED_DEMISE") || e.Contains("STRENGTH_POTION")) return 5;
        if (e.Contains("BOTTLED_POTENTIAL") || e.Contains("CLARITY") || e.Contains("CURE_ALL") ||
            e.Contains("DROPLET_OF_PRECOGNITION") || e.Contains("ENERGY_POTION") || e.Contains("GAMBLERS_BREW") ||
            e.Contains("LIQUID_MEMORIES") || e.Contains("RADIANT_TINCTURE") || e.Contains("SNECKO_OIL") ||
            e.Contains("SWIFT_POTION") || e.Contains("TOUCH_OF_INSANITY")) return 6;
        if (e.Contains("BEETLE_JUICE") || e.Contains("POTION_OF_BINDING") || e.Contains("SHACKLING_POTION") ||
            e.Contains("VULNERABLE_POTION") || e.Contains("WEAK_POTION")) return 7;
        if (e.Contains("DUPLICATOR")) return 8;
        if (e.Contains("POWER_POTION") || e.Contains("OROBIC_ACID")) return 9;
        if (e.Contains("FAIRY_IN_A_BOTTLE")) return 10;
        return 11;
    }

    private readonly struct PlayerPowerSnapshot
    {
        public readonly int Focus, Strength, Dexterity, Artifact, Buffer, Intangible;
        public readonly int EchoForm, EchoUsed, BiasedCog, Loop, Electrodynamics;
        public readonly int Coolant, ConsumingShadow, Hailstorm, Thunder, Storm;
        public readonly int SelfRepair, MachineLearning, Subroutine, Spinner;
        public readonly int Weak, Vuln, Frail, Sandpit, RetainsBlock, DoubleNext;
        public readonly int Surrounded, NextTurnEnergy, Regen, HexActive, DampenActive, NoBlock;
        public readonly int Metallicize, PlatedArmor, CreativeAi, Heatsinks, StaticDischarge;

        public PlayerPowerSnapshot(Creature? c)
        {
            Focus = Strength = Dexterity = Artifact = Buffer = Intangible = 0;
            EchoForm = EchoUsed = BiasedCog = Loop = Electrodynamics = 0;
            Coolant = ConsumingShadow = Hailstorm = Thunder = Storm = 0;
            SelfRepair = MachineLearning = Subroutine = Spinner = 0;
            Weak = Vuln = Frail = Sandpit = RetainsBlock = DoubleNext = 0;
            Surrounded = NextTurnEnergy = Regen = HexActive = DampenActive = NoBlock = 0;
            Metallicize = PlatedArmor = CreativeAi = Heatsinks = StaticDischarge = 0;

            if (c?.Powers == null) return;
            foreach (var pw in c.Powers)
            {
                if (pw == null) continue;
                var id = pw.Id.Entry.ToUpperInvariant();
                int amt = pw.Amount;
                switch (id)
                {
                    case "FOCUS_POWER": Focus += amt; break;
                    case "STRENGTH_POWER": Strength += amt; break;
                    case "DEXTERITY_POWER": Dexterity += amt; break;
                    case "ARTIFACT_POWER": Artifact += amt; break;
                    case "BUFFER_POWER": Buffer += amt; break;
                    case "INTANGIBLE_POWER": Intangible += amt; break;
                    case "ECHO_FORM_POWER": EchoForm += amt; break;
                    case "BIASED_COGNITION_POWER":
                    case "BIAS_POWER": BiasedCog += amt; break;
                    case "LOOP_POWER": Loop += amt; break;
                    case "ELECTRODYNAMICS_POWER": Electrodynamics += amt; break;
                    case "COOLANT_POWER": Coolant += amt; break;
                    case "CONSUMING_SHADOW_POWER": ConsumingShadow += amt; break;
                    case "HAILSTORM_POWER": Hailstorm += amt; break;
                    case "THUNDER_POWER": Thunder += amt; break;
                    case "STORM_POWER": Storm += amt; break;
                    case "SELF_REPAIR_POWER": SelfRepair += amt; break;
                    case "MACHINE_LEARNING_POWER": MachineLearning += amt; break;
                    case "SUBROUTINE_POWER": Subroutine += amt; break;
                    case "SPINNER_POWER": Spinner += amt; break;
                    case "WEAK_POWER": Weak += amt; break;
                    case "VULNERABLE_POWER": Vuln += amt; break;
                    case "FRAIL_POWER": Frail += amt; break;
                    case "SANDPIT_POWER": Sandpit += amt; break;
                    case "BLUR_POWER":
                    case "BARRICADE_POWER": RetainsBlock = 1; break;
                    case "SIGNAL_BOOST_POWER":
                    case "DOUBLE_TAP_POWER": DoubleNext += amt; break;
                    case "SURROUNDED_POWER": Surrounded = 1; break;
                    case "ENERGIZED_POWER":
                    case "ENERGY_NEXT_TURN_POWER":
                    case "NEXT_TURN_ENERGY_POWER": NextTurnEnergy += amt; break;
                    case "REGEN_POWER": Regen += amt; break;
                    case "HEX_POWER": HexActive = 1; break;
                    case "DAMPEN_POWER": DampenActive = 1; break;
                    case "NO_BLOCK_POWER": NoBlock = 1; break;
                    case "METALLICIZE_POWER": Metallicize += amt; break;
                    case "PLATING_POWER":
                    case "PLATED_ARMOR_POWER": PlatedArmor += amt; break;
                    case "CREATIVE_AI_POWER": CreativeAi += amt; break;
                    case "HEATSINKS_POWER": Heatsinks += amt; break;
                    case "STATIC_DISCHARGE_POWER": StaticDischarge += amt; break;
                    default:
                        if (id.Contains("INTANGIBLE")) Intangible += amt;
                        else if (id.Contains("ECHO_FORM")) EchoForm += amt;
                        else if (id.Contains("ELECTRODYNAMICS")) Electrodynamics += amt;
                        else if (id.Contains("SANDPIT")) Sandpit += amt;
                        break;
                }
            }
        }
    }

    private static void ReadEnemyIntent(
        Creature enemy, List<Creature>? playerCreatures,
        out float perHit, out int hits, out float totalDmg, out float intentBlock,
        out bool isAtk, out bool isDef, out bool isBuff, out bool isDebuff)
    {
        perHit = 0f;
        hits = 0;
        totalDmg = 0f;
        intentBlock = 0f;
        isAtk = isDef = isBuff = isDebuff = false;

        bool rawBuff = false, rawDebuff = false;
        try
        {
            var intents = enemy.Monster?.NextMove?.Intents;
            if (intents == null) return;
            foreach (var intent in intents)
            {
                if (intent == null) continue;
                var itStr = intent.IntentType.ToString();
                if (intent is AttackIntent atk && playerCreatures != null)
                {
                    isAtk = true;
                    int r = Math.Max(1, atk.Repeats);
                    int tot = Math.Max(0, atk.GetTotalDamage(playerCreatures, enemy));
                    int single = r > 1 ? Math.Max(0, atk.GetSingleDamage(playerCreatures, enemy)) : tot;
                    perHit = Math.Max(perHit, single);
                    hits += r;
                    totalDmg += tot;
                }
                else if (itStr.Contains("Defend", StringComparison.OrdinalIgnoreCase))
                {
                    isDef = true;
                    intentBlock = Math.Max(intentBlock, 10f);
                }
                else if (itStr.Contains("Buff", StringComparison.OrdinalIgnoreCase))
                {
                    rawBuff = true;
                }
                else if (itStr.Contains("Debuff", StringComparison.OrdinalIgnoreCase) ||
                         itStr.Contains("Status", StringComparison.OrdinalIgnoreCase))
                {
                    rawDebuff = true;
                }
            }
        }
        catch { }
        if (!isAtk && !isDef)
        {
            if (rawDebuff && !rawBuff) isDebuff = true;
            else if (rawBuff) isBuff = true;
        }
    }

    private static void ReadCardStats(
        CardModel card, int energy,
        out int baseDmg, out int hits, out int baseBlock, out int drawAmt, out int energyAmt)
    {
        baseDmg = 0;
        hits = 1;
        baseBlock = 0;
        drawAmt = 0;
        energyAmt = 0;
        try
        {
            foreach (var dv in card.DynamicVars.Values)
            {
                var name = dv.Name;
                if (name.Equals("Damage", StringComparison.OrdinalIgnoreCase) ||
                    name.Equals("CalculatedDamage", StringComparison.OrdinalIgnoreCase))
                    baseDmg = Math.Max(baseDmg, (int)dv.BaseValue);
                else if (name.Equals("Block", StringComparison.OrdinalIgnoreCase))
                    baseBlock = Math.Max(baseBlock, (int)dv.BaseValue);
                else if (name.Equals("Repeat", StringComparison.OrdinalIgnoreCase))
                    hits = Math.Max(1, (int)dv.BaseValue);
                else if (name.Equals("Cards", StringComparison.OrdinalIgnoreCase))
                    drawAmt = Math.Max(drawAmt, (int)dv.BaseValue);
                else if (name.Equals("Energy", StringComparison.OrdinalIgnoreCase))
                    energyAmt = Math.Max(energyAmt, (int)dv.BaseValue);
            }
        }
        catch { }
        if (hits == 1 && card.EnergyCost?.CostsX == true)
            hits = Math.Max(0, energy);
    }

    private static int GetCardCost(CardModel card, int energy)
    {
        if (card.EnergyCost == null) return 0;
        if (card.EnergyCost.CostsX) return Math.Max(0, energy);
        try { return Math.Max(0, card.EnergyCost.GetAmountToSpend()); }
        catch { return 0; }
    }

    private static bool CardHasExhaust(CardModel card)
    {
        if (card.Keywords == null) return false;
        foreach (var kw in card.Keywords)
        {
            if (kw == CardKeyword.Exhaust) return true;
        }
        return false;
    }

    private static int ClassifyOrbKind(OrbModel orb)
    {
        var n = orb.GetType().Name;
        if (n.Contains("Lightning", StringComparison.OrdinalIgnoreCase)) return 1;
        if (n.Contains("Frost", StringComparison.OrdinalIgnoreCase)) return 2;
        if (n.Contains("Dark", StringComparison.OrdinalIgnoreCase)) return 3;
        if (n.Contains("Plasma", StringComparison.OrdinalIgnoreCase)) return 4;
        if (n.Contains("Glass", StringComparison.OrdinalIgnoreCase)) return 5;
        return 0;
    }

    private static void ExtractObsAndPowers(
        CombatState cs, Player player, int act, int floor, int roomType,
        Span<float> outObs, out PlayerPowerSnapshot pp)
    {
        outObs.Slice(0, OBS_DIM).Clear();
        var creature = player.Creature;
        var pcs = player.PlayerCombatState;
        pp = new PlayerPowerSnapshot(creature);

        float actF = act;
        float floorF = floor;
        float roundF = Math.Max(1, cs.RoundNumber);
        bool isMonster = roomType == 0;
        bool isElite = roomType == 1;
        bool isBoss = roomType >= 2;

        float energy = pcs?.Energy ?? 0;
        float maxEnergy = pcs?.MaxEnergy ?? 3;
        var orbQueue = pcs?.OrbQueue;
        int orbSlots = orbQueue?.Capacity ?? 0;
        var orbs = orbQueue?.Orbs;
        int orbLen = orbs?.Count ?? 0;
        float emptyOrbSlots = Math.Max(0, orbSlots - orbLen);

        float hp = creature?.CurrentHp ?? 0;
        float maxHp = Math.Max(1f, creature?.MaxHp ?? 75);
        float block = creature?.Block ?? 0;

        int potionCount = 0;
        if (player.Potions != null)
        {
            foreach (var p in player.Potions)
            {
                if (p != null) potionCount++;
            }
        }
        int relicCount = player.Relics?.Count ?? 0;
        bool hasCalipers = false;
        if (player.Relics != null)
        {
            foreach (var r in player.Relics)
            {
                if (r != null && r.Id.Entry.Equals("CALIPERS", StringComparison.OrdinalIgnoreCase))
                {
                    hasCalipers = true;
                    break;
                }
            }
        }

        // Orbs summary
        int orbL = 0, orbF = 0, orbD = 0, orbP = 0, orbG = 0;
        float orbPassiveDmg = 0f, orbPassiveBlock = 0f, maxDarkEvoke = 0f, frontOrbEvoke = 0f;
        int frontOrbKind = 0;
        if (orbs != null)
        {
            for (int i = 0; i < orbs.Count; i++)
            {
                var o = orbs[i];
                if (o == null) continue;
                int kind = ClassifyOrbKind(o);
                float pv = (float)o.PassiveVal;
                float ev = (float)o.EvokeVal;
                if (i == 0)
                {
                    frontOrbKind = kind;
                    frontOrbEvoke = ev;
                }
                switch (kind)
                {
                    case 1: orbL++; orbPassiveDmg += pv; break;
                    case 2: orbF++; orbPassiveBlock += pv; break;
                    case 3: orbD++; if (ev > maxDarkEvoke) maxDarkEvoke = ev; break;
                    case 4: orbP++; break;
                    case 5: orbG++; orbPassiveDmg += pv; break;
                }
            }
        }
        // Exact az_net.rs parity: passiveBlkExtra = plating + metallicize (no orbPassiveBlock, no Loop bonus)
        float passiveBlkExtra = pp.Metallicize + pp.PlatedArmor;
        float enginePowers = pp.Storm + pp.Thunder + pp.Subroutine + pp.Coolant;
        // Enemies summary
        var playerCreatures = cs.PlayerCreatures?.ToList();
        int nAlive = 0;
        float totalEnemyHp = 0f, totalEnemyMaxHp = 0f, maxEnemyHp = 0f, minEnemyHp = float.MaxValue, totalEnemyBlock = 0f;
        float incomingDamage = 0f;
        int incomingHits = 0, incomingAttackers = 0;
        float enemyStrSum = 0f, enemyThornsSum = 0f, enemyArtifactSum = 0f;
        float enemyEnrageSum = 0f, enemyWitherSum = 0f, enemySlipperySum = 0f;
        int enemyBuffing = 0, enemyDebuffing = 0, enemyMinionCount = 0;
        float enemyVulnAny = 0f, enemyWeakAny = 0f, enemyIntangibleAny = 0f, enemyPlowAny = 0f, enemyTaintedAny = 0f;

        if (cs.Enemies != null)
        {
            foreach (var e in cs.Enemies)
            {
                if (e == null || !e.IsAlive) continue;
                nAlive++;
                float ehp = e.CurrentHp >= 999999 ? 1f : Math.Clamp(e.CurrentHp, 0, 5000);
                float emax = e.MaxHp >= 999999 ? 250f : Math.Clamp(e.MaxHp, 1, 5000);
                totalEnemyHp += ehp;
                totalEnemyMaxHp += emax;
                if (ehp > maxEnemyHp) maxEnemyHp = ehp;
                if (ehp < minEnemyHp) minEnemyHp = ehp;
                totalEnemyBlock += Math.Max(0, e.Block);

                ReadEnemyIntent(e, playerCreatures, out _, out int ehits, out float etot, out _,
                    out bool eAtk, out _, out bool eBuff, out bool eDebuff);
                if (eAtk && etot > 0f)
                {
                    incomingDamage += etot;
                    incomingHits += ehits;
                    incomingAttackers++;
                }
                if (eBuff) enemyBuffing++;
                if (eDebuff) enemyDebuffing++;

                if (e.Powers != null)
                {
                    foreach (var pw in e.Powers)
                    {
                        if (pw == null) continue;
                        var pid = pw.Id.Entry.ToUpperInvariant();
                        int amt = pw.Amount;
                        if (pid == "STRENGTH_POWER") enemyStrSum += amt;
                        else if (pid == "VULNERABLE_POWER" && amt > 0) enemyVulnAny = 1f;
                        else if (pid == "WEAK_POWER" && amt > 0) enemyWeakAny = 1f;
                        else if (pid.Contains("THORNS")) enemyThornsSum += amt;
                        else if (pid == "ARTIFACT_POWER") enemyArtifactSum += amt;
                        else if (pid.Contains("INTANGIBLE") && amt > 0) enemyIntangibleAny = 1f;
                        else if (pid.Contains("ENRAGE")) enemyEnrageSum += amt;
                        else if (pid.Contains("WITHERING_PRESENCE")) enemyWitherSum += amt;
                        else if (pid.Contains("SLIPPERY")) enemySlipperySum += amt;
                        else if (pid.Contains("PLOW") && amt > 0) enemyPlowAny = 1f;
                        else if (pid.Contains("TAINTED") && amt > 0) enemyTaintedAny = 1f;
                        else if (pid == "MINION_POWER") enemyMinionCount++;
                    }
                }
            }
        }
        if (nAlive == 0) minEnemyHp = 0f;

        float effBlock = block + orbPassiveBlock + passiveBlkExtra;
        float unblockedIfPass = Math.Max(0f, incomingDamage - effBlock);
        float blockSurplus = Math.Max(0f, effBlock - incomingDamage);
        float isLethalIfPass = (unblockedIfPass >= Math.Max(1f, hp) && pp.Buffer <= 0) ? 1f : 0f;
        // Hand summary
        var hand = pcs?.Hand?.Cards;
        int hlen = hand?.Count ?? 0;
        int playableCards = 0, handAttacks = 0, handSkills = 0, handPowers = 0, handStatusesCurses = 0;
        int handPlayableFrost = 0, handPlayableLightning = 0, handPlayableFocus = 0, handPlayableDraw = 0, handZeroCostPlayable = 0;
        float handHarmfulEot = 0f, handPlayableBlock = 0f, handPlayableDmg = 0f, hasFranticEscape = 0f;

        if (hand != null)
        {
            for (int i = 0; i < hlen; i++)
            {
                var c = hand[i];
                if (c == null) continue;
                var cid = c.Id.Entry.ToUpperInvariant();
                if (cid == "FRANTIC_ESCAPE") hasFranticEscape = 1f;
                if (cid is "BURN" or "DECAY" or "REGRET" or "DOUBT" or "INFECTION" or "TOXIC")
                    handHarmfulEot += 4f;
                switch (c.Type)
                {
                    case CardType.Attack: handAttacks++; break;
                    case CardType.Skill: handSkills++; break;
                    case CardType.Power: handPowers++; break;
                    case CardType.Status:
                    case CardType.Curse: handStatusesCurses++; break;
                }

                bool canPlay;
                try { canPlay = c.CanPlay(); }
                catch { canPlay = false; }
                if (!canPlay) continue;

                playableCards++;
                int cost = GetCardCost(c, (int)energy);
                if (cost == 0) handZeroCostPlayable++;

                ReadCardStats(c, (int)energy, out int bd, out int bh, out int bb, out int bdr, out int ben);
                if (bd > 0) handPlayableDmg += Math.Max(0, bd + pp.Strength) * bh;
                if (bb > 0) handPlayableBlock += Math.Max(0, bb + pp.Dexterity);
                if (cid is "GLACIER" or "COOLHEADED" or "COLD_SNAP" or "CHILL" or "RAINBOW") handPlayableFrost++;
                if (cid is "ZAP" or "BALL_LIGHTNING" or "TEMPEST" or "RAINBOW" or "ELECTRODYNAMICS") handPlayableLightning++;
                if (cid is "DEFRAGMENT" or "BIASED_COGNITION" or "CAPACITOR" or "ECHO_FORM" or "LOOP") handPlayableFocus++;
                if (bdr > 0 || ben > 0 || cid is "SKIM" or "COOLHEADED" or "COMPILE_DRIVER" or "TURBO" or "OVERCLOCK") handPlayableDraw++;
            }
        }

        int drawLen = pcs?.DrawPile?.Cards?.Count ?? 0;
        int discLen = pcs?.DiscardPile?.Cards?.Count ?? 0;
        int deckLen = player.Deck?.Cards?.Count ?? (hlen + drawLen + discLen);
        float exhaustEst = Math.Max(0, deckLen - (hlen + drawLen + discLen));

        float canKillAllEst = (nAlive > 0 && (handPlayableDmg + orbPassiveDmg) >= (totalEnemyHp + totalEnemyBlock)) ? 1f : 0f;
        float combatProgress = totalEnemyMaxHp > 0f ? 1f - (totalEnemyHp / Math.Max(1f, totalEnemyMaxHp)) : 1f;

        // Block 1: Run, Room & Turn Context (12) [0..12]
        outObs[0] = actF / 3f;
        outObs[1] = floorF / 8f;
        outObs[2] = NeuralMath.Clip(roundF / 10f, 0f, 5f);
        outObs[3] = roundF <= 1f ? 1f : 0f;
        outObs[4] = isMonster ? 1f : 0f;
        outObs[5] = isElite ? 1f : 0f;
        outObs[6] = isBoss ? 1f : 0f;
        outObs[7] = NeuralMath.Clip(energy / 5f, 0f, 4f);
        outObs[8] = NeuralMath.Clip(maxEnergy / 5f, 0f, 4f);
        outObs[9] = NeuralMath.Clip(orbSlots / 10f, 0f, 2f);
        outObs[10] = NeuralMath.Clip(orbLen / 10f, 0f, 2f);
        outObs[11] = NeuralMath.Clip(emptyOrbSlots / 10f, 0f, 2f);

        // Block 2: Player Vitals & Core Powers (24) [12..36]
        outObs[12] = NeuralMath.Clip(hp / 100f, 0f, 3f);
        outObs[13] = NeuralMath.Clip(maxHp / 100f, 0f, 3f);
        outObs[14] = NeuralMath.Clip(hp / maxHp, 0f, 1.5f);
        outObs[15] = NeuralMath.Clip(block / 50f, 0f, 5f);
        outObs[16] = NeuralMath.Clip(potionCount / 3f, 0f, 3f);
        outObs[17] = NeuralMath.Clip(relicCount / 20f, 0f, 3f);
        outObs[18] = NeuralMath.Clip(pp.Focus / 10f, -3f, 5f);
        outObs[19] = NeuralMath.Clip(pp.Strength / 10f, -3f, 5f);
        outObs[20] = NeuralMath.Clip(pp.Dexterity / 10f, -3f, 5f);
        outObs[21] = NeuralMath.Clip(pp.Artifact / 5f, 0f, 4f);
        outObs[22] = NeuralMath.Clip(pp.Buffer / 5f, 0f, 4f);
        outObs[23] = pp.Intangible > 0 ? 1f : 0f;
        outObs[24] = NeuralMath.Clip(pp.EchoForm / 3f, 0f, 3f);
        outObs[25] = NeuralMath.Clip(pp.Loop / 5f, 0f, 3f);
        outObs[26] = pp.Electrodynamics > 0 ? 1f : 0f;
        outObs[27] = NeuralMath.Clip(passiveBlkExtra / 20f, 0f, 4f);
        outObs[28] = NeuralMath.Clip(pp.Weak / 5f, 0f, 4f);
        outObs[29] = NeuralMath.Clip(pp.Vuln / 5f, 0f, 4f);
        outObs[30] = NeuralMath.Clip(pp.Frail / 5f, 0f, 4f);
        outObs[31] = NeuralMath.Clip(pp.Sandpit / 10f, 0f, 3f);
        outObs[32] = (pp.RetainsBlock > 0 || hasCalipers) ? 1f : 0f;
        outObs[33] = NeuralMath.Clip(pp.DoubleNext / 2f, 0f, 3f);
        outObs[34] = pp.Surrounded > 0 ? 1f : 0f;
        outObs[35] = NeuralMath.Clip(enginePowers / 5f, 0f, 4f);

        // Block 3: Orbs Detailed Summary (12) [36..48]
        outObs[36] = NeuralMath.Clip(orbL / 5f, 0f, 3f);
        outObs[37] = NeuralMath.Clip(orbF / 5f, 0f, 3f);
        outObs[38] = NeuralMath.Clip(orbD / 5f, 0f, 3f);
        outObs[39] = NeuralMath.Clip(orbP / 5f, 0f, 3f);
        outObs[40] = NeuralMath.Clip(orbG / 5f, 0f, 3f);
        outObs[41] = NeuralMath.Clip(orbPassiveDmg / 30f, 0f, 5f);
        outObs[42] = NeuralMath.Clip(orbPassiveBlock / 30f, 0f, 5f);
        outObs[43] = NeuralMath.Clip(maxDarkEvoke / 50f, 0f, 6f);
        outObs[44] = NeuralMath.Clip(frontOrbEvoke / 30f, 0f, 5f);
        outObs[45] = frontOrbKind == 2 ? 1f : 0f;
        outObs[46] = (frontOrbKind == 3 || frontOrbKind == 4) ? 1f : 0f;
        outObs[47] = (orbSlots > 0 && orbLen >= orbSlots) ? 1f : 0f;

        // Block 4: Hand & Pile Summary (18) [48..66]
        outObs[48] = NeuralMath.Clip(hlen / 10f, 0f, 2f);
        outObs[49] = NeuralMath.Clip(drawLen / 30f, 0f, 3f);
        outObs[50] = NeuralMath.Clip(discLen / 30f, 0f, 3f);
        outObs[51] = NeuralMath.Clip(exhaustEst / 20f, 0f, 3f);
        outObs[52] = NeuralMath.Clip(playableCards / 10f, 0f, 2f);
        outObs[53] = NeuralMath.Clip(handAttacks / 10f, 0f, 2f);
        outObs[54] = NeuralMath.Clip(handSkills / 10f, 0f, 2f);
        outObs[55] = NeuralMath.Clip(handPowers / 10f, 0f, 2f);
        outObs[56] = NeuralMath.Clip(handStatusesCurses / 10f, 0f, 2f);
        outObs[57] = NeuralMath.Clip(handHarmfulEot / 20f, 0f, 3f);
        outObs[58] = NeuralMath.Clip(handPlayableBlock / 40f, 0f, 5f);
        outObs[59] = NeuralMath.Clip(handPlayableDmg / 60f, 0f, 5f);
        outObs[60] = NeuralMath.Clip(handPlayableFrost / 5f, 0f, 2f);
        outObs[61] = NeuralMath.Clip(handPlayableLightning / 5f, 0f, 2f);
        outObs[62] = NeuralMath.Clip(handPlayableFocus / 3f, 0f, 3f);
        outObs[63] = NeuralMath.Clip(handPlayableDraw / 5f, 0f, 2f);
        outObs[64] = NeuralMath.Clip(handZeroCostPlayable / 5f, 0f, 3f);
        outObs[65] = hasFranticEscape;

        // Block 5: Enemies, Intents & Boss Mechanics (30) [66..96]
        outObs[66] = NeuralMath.Clip(nAlive / 5f, 0f, 3f);
        outObs[67] = NeuralMath.Clip(totalEnemyHp / 300f, 0f, 5f);
        outObs[68] = NeuralMath.Clip(maxEnemyHp / 300f, 0f, 5f);
        outObs[69] = NeuralMath.Clip(minEnemyHp / 150f, 0f, 5f);
        outObs[70] = NeuralMath.Clip(totalEnemyBlock / 60f, 0f, 5f);
        outObs[71] = NeuralMath.Clip(incomingDamage / 60f, 0f, 5f);
        outObs[72] = NeuralMath.Clip(incomingHits / 10f, 0f, 4f);
        outObs[73] = NeuralMath.Clip(incomingAttackers / 5f, 0f, 3f);
        outObs[74] = NeuralMath.Clip(incomingDamage / Math.Max(1f, hp), 0f, 3f);
        outObs[75] = NeuralMath.Clip(unblockedIfPass / 50f, 0f, 5f);
        outObs[76] = NeuralMath.Clip(unblockedIfPass / Math.Max(1f, hp), 0f, 3f);
        outObs[77] = isLethalIfPass;
        outObs[78] = NeuralMath.Clip(blockSurplus / 30f, 0f, 5f);
        outObs[79] = NeuralMath.Clip(enemyStrSum / 10f, -3f, 5f);
        outObs[80] = enemyVulnAny;
        outObs[81] = enemyWeakAny;
        outObs[82] = NeuralMath.Clip(enemyThornsSum / 10f, 0f, 4f);
        outObs[83] = NeuralMath.Clip(enemyArtifactSum / 5f, 0f, 4f);
        outObs[84] = enemyIntangibleAny;
        outObs[85] = NeuralMath.Clip(enemyBuffing / 3f, 0f, 3f);
        outObs[86] = NeuralMath.Clip(enemyDebuffing / 3f, 0f, 3f);
        outObs[87] = NeuralMath.Clip(enemyEnrageSum / 5f, 0f, 4f);
        outObs[88] = NeuralMath.Clip(enemyWitherSum / 5f, 0f, 4f);
        outObs[89] = NeuralMath.Clip(enemySlipperySum / 5f, 0f, 4f);
        outObs[90] = enemyPlowAny;
        outObs[91] = enemyTaintedAny;
        outObs[92] = NeuralMath.Clip(enemyMinionCount / 4f, 0f, 3f);
        outObs[93] = canKillAllEst;
        // During rollouts az_net.rs passes potions = &[], so hasUsablePotion is 0
        outObs[94] = 0f;
        outObs[95] = NeuralMath.Clip(combatProgress, 0f, 1f);
    }

    internal static int ComputeEnemyEffectiveHp(Creature e, out bool active, out int adaptable)
    {
        adaptable = 0;
        int painfulStabs = 0;
        if (e.Powers != null)
        {
            foreach (var pw in e.Powers)
            {
                if (pw == null) continue;
                var pid = pw.Id.Entry.ToUpperInvariant();
                if (pid.Contains("ADAPTABLE")) adaptable += pw.Amount;
                else if (pid.Contains("PAINFUL_STABS")) painfulStabs = 1;
            }
        }
        active = (e.IsAlive && e.CurrentHp > 0) || (adaptable > 0 && e.MaxHp >= 90 && e.MaxHp < 999999);
        if (!active) return -1;
        // Sentinel HP (e.g., Waterfall Giant AboutToBlow sets CurrentHp/MaxHp = 999,999,999):
        // keep active=true (player must still survive the explosion), but never emit 999,999,999!
        if (e.CurrentHp >= 999999 || e.MaxHp >= 999999)
            return 1;
        if (adaptable > 0)
        {
            if (e.MaxHp >= 90 && e.MaxHp <= 130 && painfulStabs == 0)
            {
                int rem = e.MaxHp >= 110 ? (212 + 313) : (200 + 300);
                return e.CurrentHp + rem;
            }
            if (e.MaxHp >= 180 && e.MaxHp <= 235)
            {
                int p3 = e.MaxHp >= 210 ? 313 : 300;
                return e.CurrentHp + p3;
            }
            int rev = Math.Max(1, Math.Max(e.MaxHp / 2, Math.Min(25, e.MaxHp)));
            return e.CurrentHp + adaptable * rev;
        }
        return Math.Clamp(e.CurrentHp, 0, 5000);
    }

    /// <summary>
    /// Exact 96-dim obs matching rust_sim/src/az_net.rs::extract_az_features (used by InRustAzNet STS2AZ01).
    /// </summary>
    public static void ExtractObs96(
        CombatState cs, Player player, int act, int floor, int roomType, int bossId, Span<float> outObs)
    {
        _ = bossId;
        ExtractObsAndPowers(cs, player, act, floor, roomType, outObs, out _);
    }

    /// <summary>
    /// Exact 96-dim combat features matching rust_sim/src/datagen.rs::extract_combat_features_rust
    /// (used as [0..96] of ExtractRichCombat736 for RichAzNet STS2RAZ2/STS2RAZ3).
    /// </summary>
    private static void ExtractCombatFeatures96(
        CombatState cs, Player player, int act, int floor, int roomType,
        Span<float> outObs, out PlayerPowerSnapshot pp)
    {
        outObs.Slice(0, OBS_DIM).Clear();
        var creature = player.Creature;
        var pcs = player.PlayerCombatState;
        pp = new PlayerPowerSnapshot(creature);

        float hp = Math.Max(0, creature?.CurrentHp ?? 0);
        float maxHp = Math.Max(1, creature?.MaxHp ?? 75);
        float block = Math.Max(0, creature?.Block ?? 0);
        int energy = pcs?.Energy ?? 0;
        int maxEnergy = pcs?.MaxEnergy ?? 3;

        var orbQueue = pcs?.OrbQueue;
        int orbSlots = orbQueue?.Capacity ?? 0;
        var orbs = orbQueue?.Orbs;
        int orbLen = orbs?.Count ?? 0;

        int potCount = 0;
        if (player.Potions != null)
        {
            foreach (var p in player.Potions)
            {
                if (p != null) potCount++;
            }
        }

        ulong relicMask = 0UL;
        if (player.Relics != null)
        {
            foreach (var r in player.Relics)
            {
                if (r != null && RelicBitMap.TryGetValue(r.Id.Entry, out int bit) && bit >= 0 && bit < 64)
                    relicMask |= 1UL << bit;
            }
        }
        int relicBitsCount = BitOperations.PopCount(relicMask);

        // [0..10] Run & room context (10)
        outObs[0] = act / 3.0f;
        outObs[1] = floor / 50.0f;
        outObs[2] = Math.Max(1, cs.RoundNumber) / 10.0f;
        outObs[3] = roomType == 0 ? 1.0f : 0.0f;
        outObs[4] = roomType == 1 ? 1.0f : 0.0f;
        outObs[5] = roomType >= 2 ? 1.0f : 0.0f;
        outObs[6] = energy / 5.0f;
        outObs[7] = maxEnergy / 5.0f;
        outObs[8] = orbSlots / 10.0f;
        outObs[9] = orbLen / 10.0f;

        // [10..28] Player vitals & powers (18)
        outObs[10] = hp / 100.0f;
        outObs[11] = maxHp / 100.0f;
        outObs[12] = hp / maxHp;
        outObs[13] = block / 50.0f;
        outObs[14] = 0.0f; // extract_rich_combat_features passes gold = 0
        outObs[15] = potCount / 3.0f;
        outObs[16] = relicBitsCount / 20.0f;
        outObs[17] = pp.Focus / 10.0f;
        outObs[18] = pp.Strength / 10.0f;
        outObs[19] = pp.Dexterity / 10.0f;
        outObs[20] = pp.Artifact / 5.0f;
        outObs[21] = pp.Buffer / 5.0f;
        outObs[22] = pp.PlatedArmor / 20.0f;
        outObs[23] = pp.Metallicize / 20.0f;
        outObs[24] = pp.Weak / 5.0f;
        outObs[25] = pp.Vuln / 5.0f;
        outObs[26] = pp.Frail / 5.0f;
        outObs[27] = pp.Loop / 5.0f;

        // [28..38] Orbs summary (10) — no Loop bonus, matches datagen.rs exactly
        int orbL = 0, orbF = 0, orbD = 0, orbP = 0, orbG = 0;
        float orbPassiveDmg = 0.0f, orbPassiveBlock = 0.0f, maxDarkEvoke = 0.0f, frontOrbEvoke = 0.0f;
        if (orbs != null)
        {
            int olen = Math.Min(orbs.Count, RichOrbSlots);
            for (int i = 0; i < olen; i++)
            {
                var o = orbs[i];
                if (o == null) continue;
                int kind = ClassifyOrbKind(o);
                float pv = (float)o.PassiveVal;
                float ev = (float)o.EvokeVal;
                if (i == 0) frontOrbEvoke = ev;
                switch (kind)
                {
                    case 1: orbL++; orbPassiveDmg += pv; break;
                    case 2: orbF++; orbPassiveBlock += pv; break;
                    case 3: orbD++; if (ev > maxDarkEvoke) maxDarkEvoke = ev; break;
                    case 4: orbP++; break;
                    case 5: orbG++; orbPassiveDmg += pv; break;
                }
            }
        }
        float emptySlots = Math.Max(0, orbSlots - orbLen);
        outObs[28] = orbL / 5.0f;
        outObs[29] = orbF / 5.0f;
        outObs[30] = orbD / 5.0f;
        outObs[31] = orbP / 5.0f;
        outObs[32] = orbG / 5.0f;
        outObs[33] = orbPassiveDmg / 30.0f;
        outObs[34] = orbPassiveBlock / 30.0f;
        outObs[35] = maxDarkEvoke / 50.0f;
        outObs[36] = frontOrbEvoke / 30.0f;
        outObs[37] = emptySlots / 10.0f;

        // [38..54] Hand & piles summary (16)
        var hand = pcs?.Hand?.Cards;
        var draw = pcs?.DrawPile?.Cards;
        var disc = pcs?.DiscardPile?.Cards;
        int hlen = Math.Min(hand?.Count ?? 0, 12);
        int dplen = Math.Min(draw?.Count ?? 0, 48);
        int dclen = Math.Min(disc?.Count ?? 0, 48);

        int playableCards = 0, handAttacks = 0, handSkills = 0, handPowers = 0, handCurses = 0;
        float handTotalBlock = 0.0f, handTotalDmg = 0.0f;
        int handFrost = 0, handLightning = 0, handFocus = 0, handDraw = 0, handZeroCost = 0;

        if (hand != null)
        {
            for (int i = 0; i < hlen; i++)
            {
                var c = hand[i];
                if (c == null) continue;
                CardIdMap.TryGetValue(c.Id.Entry, out int cid);
                var cm = (cid >= 0 && cid < CardMetaTable.Length) ? CardMetaTable[cid] : CardMetaTable[0];
                bool upg = c.IsUpgraded;

                bool playable;
                try { playable = c.CanPlay(); }
                catch { playable = false; }
                if (playable)
                {
                    playableCards++;
                    if (GetCardCost(c, energy) == 0 && c.EnergyCost?.CostsX != true)
                        handZeroCost++;
                }

                if (cid > 0)
                {
                    switch (cm.Type)
                    {
                        case 0: handAttacks++; break;
                        case 1: handSkills++; break;
                        case 2: handPowers++; break;
                        default: handCurses++; break;
                    }
                    int blk = upg ? cm.BlkU : cm.Blk;
                    int dmg = upg ? cm.DmgU : cm.Dmg;
                    if (blk > 0) handTotalBlock += blk;
                    if (dmg > 0) handTotalDmg += dmg;
                    if (cm.Orb == 2 || (cm.Flags & (0x020 | 0x040)) != 0) handFrost++;
                    if (cm.Orb == 1 || (cm.Flags & 0x040) != 0) handLightning++;
                    if ((cm.Flags & 0x002) != 0) handFocus++;
                    if ((cm.Flags & 0x100) != 0) handDraw++;
                }
                else
                {
                    switch (c.Type)
                    {
                        case CardType.Attack: handAttacks++; break;
                        case CardType.Skill: handSkills++; break;
                        case CardType.Power: handPowers++; break;
                        default: handCurses++; break;
                    }
                }
            }
        }

        outObs[38] = hlen / 10.0f;
        outObs[39] = dplen / 30.0f;
        outObs[40] = dclen / 30.0f;
        outObs[41] = 0.0f;
        outObs[42] = playableCards / 10.0f;
        outObs[43] = handAttacks / 10.0f;
        outObs[44] = handSkills / 10.0f;
        outObs[45] = handPowers / 10.0f;
        outObs[46] = handCurses / 5.0f;
        outObs[47] = handTotalBlock / 40.0f;
        outObs[48] = handTotalDmg / 60.0f;
        outObs[49] = handFrost / 5.0f;
        outObs[50] = handLightning / 5.0f;
        outObs[51] = handFocus / 3.0f;
        outObs[52] = handDraw / 5.0f;
        outObs[53] = handZeroCost / 5.0f;

        // [54..72] Enemy summary (18)
        var playerCreatures = cs.PlayerCreatures?.ToList();
        int aliveEnemies = 0;
        float totalEnemyHp = 0.0f, maxEnemyHp = 0.0f, minEnemyHp = 1e9f, totalEnemyBlock = 0.0f;
        float incomingDamage = 0.0f;
        int incomingHits = 0, incomingAttackers = 0;
        float enemyStrSum = 0.0f, enemyVulnAny = 0.0f, enemyWeakAny = 0.0f;
        float enemyThornsSum = 0.0f, enemyArtifactSum = 0.0f, enemyIntangibleAny = 0.0f;
        int enemyBuffing = 0, enemyDebuffing = 0;

        if (cs.Enemies != null)
        {
            foreach (var e in cs.Enemies)
            {
                if (e == null) continue;
                int effHpI = ComputeEnemyEffectiveHp(e, out bool active, out _);
                if (!active) continue;
                aliveEnemies++;
                float ehp = effHpI;
                totalEnemyHp += ehp;
                if (ehp > maxEnemyHp) maxEnemyHp = ehp;
                if (ehp < minEnemyHp) minEnemyHp = ehp;
                totalEnemyBlock += Math.Max(0, e.Block);

                ReadEnemyIntent(e, playerCreatures, out _, out int ehits, out float etot, out _,
                    out bool eAtk, out _, out bool eBuff, out bool eDebuff);
                if (eAtk && etot > 0.0f && ehits > 0)
                {
                    incomingDamage += etot;
                    incomingHits += ehits;
                    incomingAttackers++;
                }
                if (eBuff) enemyBuffing++;
                else if (eDebuff) enemyDebuffing++;

                if (e.Powers != null)
                {
                    foreach (var pw in e.Powers)
                    {
                        if (pw == null) continue;
                        var pid = pw.Id.Entry.ToUpperInvariant();
                        int amt = pw.Amount;
                        if (pid == "STRENGTH_POWER") enemyStrSum += amt;
                        else if (pid == "VULNERABLE_POWER" && amt > 0) enemyVulnAny = 1.0f;
                        else if (pid == "WEAK_POWER" && amt > 0) enemyWeakAny = 1.0f;
                        else if (pid.Contains("THORNS") || pid.Contains("SHARP_HIDE")) enemyThornsSum += amt;
                        else if (pid == "ARTIFACT_POWER") enemyArtifactSum += amt;
                        else if (pid.Contains("INTANGIBLE") && amt > 0) enemyIntangibleAny = 1.0f;
                    }
                }
            }
        }
        if (aliveEnemies == 0) minEnemyHp = 0.0f;
        float unblockedIfPass = Math.Max(0.0f, incomingDamage - block - orbPassiveBlock);
        float safeHp = Math.Max(1.0f, hp);

        outObs[54] = aliveEnemies / 5.0f;
        outObs[55] = NeuralMath.Clip(totalEnemyHp / 300.0f, 0.0f, 15.0f);
        outObs[56] = NeuralMath.Clip(maxEnemyHp / 300.0f, 0.0f, 15.0f);
        outObs[57] = NeuralMath.Clip(minEnemyHp / 100.0f, 0.0f, 15.0f);
        outObs[58] = totalEnemyBlock / 50.0f;
        outObs[59] = incomingDamage / 60.0f;
        outObs[60] = incomingHits / 10.0f;
        outObs[61] = incomingAttackers / 5.0f;
        outObs[62] = Math.Min(incomingDamage / safeHp, 5.0f);
        outObs[63] = Math.Min(unblockedIfPass / safeHp, 5.0f);
        outObs[64] = enemyStrSum / 15.0f;
        outObs[65] = enemyVulnAny;
        outObs[66] = enemyWeakAny;
        outObs[67] = enemyThornsSum / 10.0f;
        outObs[68] = enemyArtifactSum / 5.0f;
        outObs[69] = enemyIntangibleAny;
        outObs[70] = enemyBuffing / 5.0f;
        outObs[71] = enemyDebuffing / 5.0f;

        // [72..96] Deck summary (24) over hand + draw_pile + discard_pile
        int dSize = 0, dFocus = 0, dFrost = 0, dLightning = 0, dDark = 0, dPlasma = 0, dGlass = 0;
        int dOrbs = 0, dOrbSlots = 0, dAoe = 0, dScaling = 0, dCoreScaling = 0, dStatusCreators = 0;
        int dDraw = 0, dEnergy = 0, dBlock = 0, dAttacks = 0, dSkills = 0, dPowers = 0, dCurses = 0;
        int dStrikes = 0, dDefends = 0, dUpgraded = 0;
        uint orbTypeMask = 0u;

        void TallyCard(CardModel c)
        {
            CardIdMap.TryGetValue(c.Id.Entry, out int cid);
            var cm = (cid >= 0 && cid < CardMetaTable.Length) ? CardMetaTable[cid] : CardMetaTable[0];
            bool upg = c.IsUpgraded;
            dSize++;
            if (upg) dUpgraded++;
            switch (cm.Type)
            {
                case 0: dAttacks++; break;
                case 1: dSkills++; break;
                case 2: dPowers++; dScaling++; break;
                default: dCurses++; break;
            }
            if ((cm.Flags & 0x001) != 0) dStrikes++;
            if (cid == 24) dDefends++; // DEFEND_DEFECT
            if ((cm.Flags & 0x002) != 0) dFocus++;
            if ((cm.Flags & 0x004) != 0) dCoreScaling++;
            if ((cm.Flags & 0x008) != 0) dOrbSlots++;
            if ((cm.Flags & 0x010) != 0) dAoe++;
            bool isOrb = false;
            switch (cm.Orb)
            {
                case 2: dFrost++; orbTypeMask |= 1u << 0; isOrb = true; break;
                case 1: dLightning++; orbTypeMask |= 1u << 1; isOrb = true; break;
                case 3: dDark++; orbTypeMask |= 1u << 2; isOrb = true; break;
                case 4: dPlasma++; orbTypeMask |= 1u << 3; isOrb = true; break;
                case 5: dGlass++; orbTypeMask |= 1u << 4; isOrb = true; break;
            }
            if ((cm.Flags & 0x040) != 0)
            {
                dFrost++; dLightning++; dDark++;
                orbTypeMask |= 0b111u;
                isOrb = true;
            }
            if (isOrb) dOrbs++;
            if ((cm.Flags & 0x080) != 0) dStatusCreators++;
            if ((cm.Flags & 0x100) != 0) dDraw++;
            if ((cm.Flags & 0x200) != 0) dEnergy++;
            if ((upg ? cm.BlkU : cm.Blk) > 0) dBlock++;
        }

        if (hand != null) for (int i = 0; i < hlen; i++) if (hand[i] != null) TallyCard(hand[i]);
        if (draw != null) for (int i = 0; i < dplen; i++) if (draw[i] != null) TallyCard(draw[i]);
        if (disc != null) for (int i = 0; i < dclen; i++) if (disc[i] != null) TallyCard(disc[i]);

        outObs[72] = dSize / 30.0f;
        outObs[73] = dFocus / 5.0f;
        outObs[74] = dFrost / 8.0f;
        outObs[75] = dLightning / 8.0f;
        outObs[76] = dDark / 4.0f;
        outObs[77] = dPlasma / 4.0f;
        outObs[78] = dGlass / 4.0f;
        outObs[79] = dOrbs / 15.0f;
        outObs[80] = dOrbSlots / 4.0f;
        outObs[81] = dAoe / 5.0f;
        outObs[82] = dScaling / 8.0f;
        outObs[83] = dCoreScaling / 6.0f;
        outObs[84] = BitOperations.PopCount(orbTypeMask) / 5.0f;
        outObs[85] = dStatusCreators / 5.0f;
        outObs[86] = dDraw / 8.0f;
        outObs[87] = dEnergy / 8.0f;
        outObs[88] = dBlock / 12.0f;
        outObs[89] = dAttacks / 15.0f;
        outObs[90] = dSkills / 15.0f;
        outObs[91] = dPowers / 10.0f;
        outObs[92] = dCurses / 5.0f;
        outObs[93] = dStrikes / 6.0f;
        outObs[94] = dDefends / 6.0f;
        outObs[95] = dUpgraded / 15.0f;
    }

    public static void ExtractRichCombat736(
        CombatState cs, Player player, int act, int floor, int roomType, int bossId, Span<float> outRich)
    {
        if (outRich.Length < RICH_DIM) return;
        outRich.Slice(OBS_DIM, RICH_DIM - OBS_DIM).Clear();

        // 1) [0..96] exact datagen obs_96
        ExtractCombatFeatures96(cs, player, act, floor, roomType, outRich.Slice(0, OBS_DIM), out var pp);

        var pcs = player.PlayerCombatState;
        var playerCreatures = cs.PlayerCreatures?.ToList();

        // 2) [96..216] Per-Enemy Rich Slots (5 x 24), sorted alive-first then effective HP desc
        if (cs.Enemies != null && cs.Enemies.Count > 0)
        {
            var enemies = new List<(Creature e, bool active, int effHp)>(cs.Enemies.Count);
            foreach (var e in cs.Enemies)
            {
                if (e == null) continue;
                int effHp = ComputeEnemyEffectiveHp(e, out bool active, out _);
                enemies.Add((e, active, effHp));
            }
            enemies.Sort((a, b) =>
            {
                if (a.active != b.active) return a.active ? -1 : 1;
                return b.effHp.CompareTo(a.effHp);
            });
            int slots = Math.Min(enemies.Count, RichEnemySlots);
            for (int slot = 0; slot < slots; slot++)
            {
                var (e, active, _) = enemies[slot];
                int b = RichOffEnemies + slot * RichEnemyStride;
                float hp = e.CurrentHp >= 999999 ? 1f : Math.Clamp(e.CurrentHp, 0, 5000);
                float maxHp = e.MaxHp >= 999999 ? 250f : Math.Clamp(e.MaxHp, 1, 5000);

                float perHit = 0f, totalInc = 0f, intentBlk = 0f;
                int hits = 0;
                bool isAtk = false, isDef = false, isBuff = false, isDebuff = false;
                if (active)
                {
                    ReadEnemyIntent(e, playerCreatures, out perHit, out hits, out totalInc, out intentBlk,
                        out isAtk, out isDef, out isBuff, out isDebuff);
                }

                int eStr = 0, eWeak = 0, eVuln = 0, eArt = 0, eAdapt = 0, eEnrage = 0;
                int ePainful = 0, eWither = 0, eMinion = 0, eCrab = 0, eNemesis = 0, eIntang = 0, eSandpit = 0, eHex = 0;
                if (e.Powers != null)
                {
                    foreach (var pw in e.Powers)
                    {
                        if (pw == null) continue;
                        var pid = pw.Id.Entry.ToUpperInvariant();
                        int amt = pw.Amount;
                        if (pid == "STRENGTH_POWER") eStr += amt;
                        else if (pid == "WEAK_POWER") eWeak += amt;
                        else if (pid == "VULNERABLE_POWER") eVuln += amt;
                        else if (pid == "ARTIFACT_POWER") eArt += amt;
                        else if (pid.Contains("ADAPTABLE")) eAdapt += amt;
                        else if (pid.Contains("ENRAGE")) eEnrage += amt;
                        else if (pid.Contains("PAINFUL_STABS")) ePainful = 1;
                        else if (pid.Contains("WITHERING_PRESENCE")) eWither += amt;
                        else if (pid == "MINION_POWER") eMinion = 1;
                        else if (pid.Contains("CRAB_RAGE")) eCrab = 1;
                        else if (pid.Contains("NEMESIS")) eNemesis = 1;
                        else if (pid.Contains("INTANGIBLE")) eIntang += amt;
                        else if (pid.Contains("SANDPIT")) eSandpit += amt;
                        else if (pid.Contains("HEX") || pid.Contains("DAMPEN")) eHex = 1;
                    }
                }

                outRich[b + 0] = active ? 1f : 0f;
                outRich[b + 1] = NeuralMath.Clip(hp / 500f, 0f, 10f);
                outRich[b + 2] = NeuralMath.Clip(maxHp / 500f, 0f, 10f);
                outRich[b + 3] = active ? Math.Min(hp / maxHp, 1.5f) : 0f;
                outRich[b + 4] = Math.Max(0, e.Block) / 100f;
                outRich[b + 5] = eStr / 20f;
                outRich[b + 6] = perHit / 50f;
                outRich[b + 7] = hits / 5f;
                outRich[b + 8] = totalInc / 60f;
                outRich[b + 9] = intentBlk / 40f;
                outRich[b + 10] = isAtk ? 1f : 0f;
                outRich[b + 11] = isDef ? 1f : 0f;
                outRich[b + 12] = isBuff ? 1f : 0f;
                outRich[b + 13] = isDebuff ? 1f : 0f;
                outRich[b + 14] = eWeak / 5f;
                outRich[b + 15] = eVuln / 5f;
                outRich[b + 16] = eArt / 5f;
                outRich[b + 17] = eAdapt;
                outRich[b + 18] = eEnrage / 5f;
                outRich[b + 19] = ePainful;
                outRich[b + 20] = eWither / 6f;
                outRich[b + 21] = eMinion;
                outRich[b + 22] = eCrab;
                outRich[b + 23] = eNemesis + eIntang * 2f + eSandpit * 0.25f + eHex * 0.5f;
            }
        }

        // 3) [216..276] Ordered Orb Queue Slots (10 x 6)
        var orbQueue = pcs?.OrbQueue;
        int orbSlots = Math.Min(orbQueue?.Capacity ?? 0, RichOrbSlots);
        var orbs = orbQueue?.Orbs;
        int orbLen = Math.Min(orbs?.Count ?? 0, RichOrbSlots);
        for (int slot = 0; slot < RichOrbSlots; slot++)
        {
            int b = RichOffOrbs + slot * RichOrbStride;
            if (slot < orbSlots) outRich[b + 0] = 1f;
            if (slot < orbLen && orbs != null && orbs[slot] != null)
            {
                var o = orbs[slot];
                int kind = ClassifyOrbKind(o);
                float pv = (float)o.PassiveVal;
                float ev = (float)o.EvokeVal;
                switch (kind)
                {
                    case 1: outRich[b + 1] = 1f; outRich[b + 5] = pv / 15f; break;
                    case 2: outRich[b + 2] = 1f; outRich[b + 5] = pv / 15f; break;
                    case 3: outRich[b + 3] = 1f; outRich[b + 5] = ev / 50f; break;
                    case 4: outRich[b + 4] = 1f; outRich[b + 5] = pv / 15f; break;
                    case 5: outRich[b + 4] = 1f; outRich[b + 5] = pv / 15f; break;
                }
            }
        }

        // 4) [276..624] Exact Pile Card-ID Counts (Hand, Draw, Discard), count / 4.0
        int hlen = 0, handUpg = 0;
        var hand = pcs?.Hand?.Cards;
        if (hand != null)
        {
            hlen = hand.Count;
            for (int i = 0; i < hlen; i++)
            {
                var c = hand[i];
                if (c == null) continue;
                if (CardIdMap.TryGetValue(c.Id.Entry, out int cid) && cid < RichPileCardDim)
                    outRich[RichOffHandIds + cid] += 0.25f;
                if (c.IsUpgraded) handUpg++;
            }
        }

        int dlen = 0, drawUpg = 0;
        var draw = pcs?.DrawPile?.Cards;
        if (draw != null)
        {
            dlen = draw.Count;
            for (int i = 0; i < dlen; i++)
            {
                var c = draw[i];
                if (c == null) continue;
                if (CardIdMap.TryGetValue(c.Id.Entry, out int cid) && cid < RichPileCardDim)
                    outRich[RichOffDrawIds + cid] += 0.25f;
                if (c.IsUpgraded) drawUpg++;
            }
        }

        int xlen = 0, discUpg = 0;
        var disc = pcs?.DiscardPile?.Cards;
        if (disc != null)
        {
            xlen = disc.Count;
            for (int i = 0; i < xlen; i++)
            {
                var c = disc[i];
                if (c == null) continue;
                if (CardIdMap.TryGetValue(c.Id.Entry, out int cid) && cid < RichPileCardDim)
                    outRich[RichOffDiscardIds + cid] += 0.25f;
                if (c.IsUpgraded) discUpg++;
            }
        }

        // 5) [624..684] Exact combat relic bits 0..60
        if (player.Relics != null)
        {
            foreach (var r in player.Relics)
            {
                if (r != null && RelicBitMap.TryGetValue(r.Id.Entry, out int bit) && bit < RichRelicBits)
                    outRich[RichOffRelics + bit] = 1f;
            }
        }

        // 6) [684..700] Boss ID one-hot (0..13) + act/3, floor/8, room_code/2
        int bidx = (bossId >= 0 && bossId < RichBossOneHotDim) ? bossId : 0;
        outRich[RichOffBossCtx + bidx] = 1f;
        int ctxOff = RichOffBossCtx + RichBossOneHotDim; // 697
        outRich[ctxOff + 0] = act / 3f;
        outRich[ctxOff + 1] = floor / 8f;
        outRich[ctxOff + 2] = roomType / 2f;

        // 7) [700..712] Held Potion Summary (12 floats)
        int potCount = 0;
        if (player.Potions != null)
        {
            foreach (var p in player.Potions)
            {
                if (p == null) continue;
                potCount++;
                int bucket = ClassifyPotionBucket(p.Id.Entry);
                outRich[RichOffPotions + bucket] += 1f;
            }
        }
        outRich[RichOffPotions + 0] = potCount / 5f;

        // 8) [712..736] Extra Defect Powers, Combat Mechanics & Per-Pile Upgraded Fractions (24 floats)
        int pOff = RichOffExtraPowers;
        outRich[pOff + 0] = pp.EchoForm / 2f;
        outRich[pOff + 1] = pp.EchoUsed;
        outRich[pOff + 2] = pp.BiasedCog / 2f;
        outRich[pOff + 3] = pp.Electrodynamics > 0 ? 1f : 0f;
        outRich[pOff + 4] = pp.Coolant / 3f;
        outRich[pOff + 5] = pp.ConsumingShadow / 2f;
        outRich[pOff + 6] = pp.Hailstorm / 10f;
        outRich[pOff + 7] = pp.Thunder / 10f;
        outRich[pOff + 8] = pp.Storm / 3f;
        outRich[pOff + 9] = pp.SelfRepair / 15f;
        outRich[pOff + 10] = pp.MachineLearning / 2f;
        outRich[pOff + 11] = pp.Subroutine / 2f;
        outRich[pOff + 12] = pp.Spinner / 2f;
        outRich[pOff + 13] = pp.Intangible / 3f;
        outRich[pOff + 14] = pp.NextTurnEnergy / 5f;
        outRich[pOff + 15] = pp.Regen / 10f;
        outRich[pOff + 16] = pp.HexActive > 0 ? 1f : 0f;
        outRich[pOff + 17] = pp.DampenActive > 0 ? 1f : 0f;
        outRich[pOff + 18] = pp.Surrounded > 0 ? 1f : 0f;
        outRich[pOff + 19] = pp.Sandpit / 5f;
        outRich[pOff + 20] = pp.NoBlock > 0 ? 1f : 0f;
        outRich[pOff + 21] = hlen > 0 ? (float)handUpg / hlen : 0f;
        outRich[pOff + 22] = dlen > 0 ? (float)drawUpg / dlen : 0f;
        outRich[pOff + 23] = xlen > 0 ? (float)discUpg / xlen : 0f;
    }

    public static void ExtractActionFeats32(
        CombatState cs, Player player, string actionKind, int handIdx, int targetIdx, Span<float> outAct)
    {
        outAct.Slice(0, ACT_DIM).Clear();
        var pcs = player.PlayerCombatState;
        float energy = pcs?.Energy ?? 0;

        if (actionKind == "end_turn")
        {
            int playableNonStatus = 0;
            var hand = pcs?.Hand?.Cards;
            if (hand != null)
            {
                foreach (var c in hand)
                {
                    if (c == null || c.Type == CardType.Status || c.Type == CardType.Curse) continue;
                    try { if (c.CanPlay()) playableNonStatus++; } catch { }
                }
            }
            outAct[2] = 1f;
            outAct[31] = NeuralMath.Clip((playableNonStatus / 5f) + (energy / 5f), 0f, 4f);
            return;
        }

        var cards = pcs?.Hand?.Cards;
        if (cards == null || handIdx < 0 || handIdx >= cards.Count)
            return;
        var card = cards[handIdx];
        if (card == null) return;

        var cid = card.Id.Entry.ToUpperInvariant();
        bool isX = card.EnergyCost?.CostsX == true;
        float cost = GetCardCost(card, (int)energy);
        ReadCardStats(card, (int)energy, out int baseDmg, out int hits, out int baseBlock, out int drawAmt, out int energyAmt);

        var pp = new PlayerPowerSnapshot(player.Creature);
        float blk = baseBlock > 0 ? Math.Max(0f, baseBlock + pp.Dexterity) : 0f;
        if (pp.Frail > 0) blk = MathF.Floor(blk * 0.75f);

        // Orbs & passive block for exact hp_saved / will_evoke parity with az_net.rs
        var orbQueue = pcs?.OrbQueue;
        int orbSlots = orbQueue?.Capacity ?? 0;
        var orbs = orbQueue?.Orbs;
        int orbLen = orbs?.Count ?? 0;
        bool orbsFull = orbSlots > 0 && orbLen >= orbSlots;
        float orbPassiveBlock = 0f, frontOrbEvoke = 0f;
        int frontOrbKind = 0;
        if (orbs != null)
        {
            for (int i = 0; i < orbs.Count; i++)
            {
                var o = orbs[i];
                if (o == null) continue;
                int ok = ClassifyOrbKind(o);
                if (i == 0)
                {
                    frontOrbKind = ok;
                    frontOrbEvoke = (float)o.EvokeVal;
                }
                if (ok == 2) orbPassiveBlock += (float)o.PassiveVal;
            }
        }
        float frostPassiveUnit = Math.Max(0f, 2f + pp.Focus);

        // Enemy summary & target metadata (matching az_net.rs [24..31] exact layout!)
        var playerCreatures = cs.PlayerCreatures?.ToList();
        Creature? targetEnemy = null;
        float targetHp = 0f, targetBlk = 0f, targetInc = 0f, targetMinion = 0f, targetThorns = 0f;
        bool targetVuln = false, targetIntang = false;
        int aliveCount = 0;
        float totalIncoming = 0f, enemyEnrageSum = 0f, enemyThornsSum = 0f;
        float aoeEffDmg = 0f, aoeKilledInc = 0f;
        int aoeKillCount = 0;
        bool isSingleTarget = card.TargetType == TargetType.AnyEnemy;
        bool isAoe = card.TargetType == TargetType.AllEnemies || cid == "CHILL";
        float perHitBase = baseDmg > 0 ? Math.Max(0f, baseDmg + pp.Strength) : 0f;
        if (pp.Weak > 0) perHitBase = MathF.Floor(perHitBase * 0.75f);

        if (cs.Enemies != null)
        {
            int aliveIdx = 0;
            foreach (var e in cs.Enemies)
            {
                if (e == null || !e.IsAlive) continue;
                ReadEnemyIntent(e, playerCreatures, out _, out _, out float eInc, out _,
                    out _, out _, out _, out _);
                totalIncoming += eInc;

                bool eVuln = false, eIntang = false, eMinion = false;
                float eThorns = 0f;
                if (e.Powers != null)
                {
                    foreach (var pw in e.Powers)
                    {
                        if (pw == null) continue;
                        var pid = pw.Id.Entry.ToUpperInvariant();
                        if (pid == "VULNERABLE_POWER" && pw.Amount > 0) eVuln = true;
                        else if (pid.Contains("INTANGIBLE") && pw.Amount > 0) eIntang = true;
                        else if (pid == "MINION_POWER") eMinion = true;
                        else if (pid.Contains("THORNS") || pid.Contains("SHARP_HIDE")) { eThorns += pw.Amount; enemyThornsSum += pw.Amount; }
                        else if (pid.Contains("ENRAGE")) enemyEnrageSum += pw.Amount;
                    }
                }

                if (isAoe && baseDmg > 0)
                {
                    float ph = eIntang ? 1f : (eVuln ? MathF.Floor(perHitBase * 1.5f) : perHitBase);
                    float d = ph * hits;
                    aoeEffDmg += d;
                    if (d >= e.CurrentHp + e.Block && d > 0f)
                    {
                        aoeKillCount++;
                        aoeKilledInc += eInc;
                    }
                }

                if ((isSingleTarget && aliveIdx == targetIdx) || (!isSingleTarget && aliveIdx == 0))
                {
                    targetEnemy = e;
                    targetHp = e.CurrentHp >= 999999 ? 1f : Math.Clamp(e.CurrentHp, 0, 5000);
                    targetBlk = Math.Max(0, e.Block);
                    targetInc = eInc;
                    targetMinion = eMinion ? 1f : 0f;
                    targetThorns = eThorns;
                    targetVuln = eVuln;
                    targetIntang = eIntang;
                }
                aliveIdx++;
                aliveCount++;
            }
        }

        float effPassiveBlock = Math.Max(0f, player.Creature?.Block ?? 0) + orbPassiveBlock + pp.Metallicize + pp.PlatedArmor;
        float unblockedIfPass = Math.Max(0f, totalIncoming - effPassiveBlock);

        float effDmg = 0f, killsAny = 0f, killsAll = 0f, killedInc = 0f;
        if (isSingleTarget && targetEnemy != null)
        {
            if (baseDmg > 0)
            {
                float ph = targetIntang ? 1f : (targetVuln ? MathF.Floor(perHitBase * 1.5f) : perHitBase);
                effDmg = ph * hits;
                if (effDmg >= targetHp + targetBlk && effDmg > 0f)
                {
                    killsAny = 1f;
                    killsAll = aliveCount == 1 ? 1f : 0f;
                    killedInc = targetInc;
                }
            }
        }
        else if (isAoe && baseDmg > 0 && aliveCount > 0)
        {
            effDmg = aoeEffDmg;
            killsAny = aoeKillCount > 0 ? 1f : 0f;
            killsAll = aoeKillCount == aliveCount ? 1f : 0f;
            killedInc = aoeKilledInc;
        }
        else if (aliveCount == 1 && baseDmg > 0 && targetEnemy != null)
        {
            float ph = targetIntang ? 1f : (targetVuln ? MathF.Floor(perHitBase * 1.5f) : perHitBase);
            effDmg = ph * hits;
            if (effDmg >= targetHp + targetBlk && effDmg > 0f)
            {
                killsAny = 1f;
                killsAll = 1f;
                killedInc = targetInc;
            }
        }
        else if (baseDmg > 0)
        {
            effDmg = baseDmg * hits;
        }

        // Exact orb channel counts matching az_net.rs
        float orbCl = 0f, orbCf = 0f, orbCdg = 0f;
        float orbCpe = cid is "DUALCAST" or "MULTI_CAST" or "QUADCAST" or "FUSION" or "METEOR_STRIKE" or "IGNITION" ? 1f : 0f;
        float totalChannels = 0f;
        if (cid == "RAINBOW")
        {
            orbCl = 1f; orbCf = 1f; orbCdg = 1f; totalChannels = 3f;
        }
        else if (cid == "CHILL")
        {
            orbCf = aliveCount; totalChannels = aliveCount;
        }
        else if (cid == "TEMPEST")
        {
            orbCl = energy + (card.IsUpgraded ? 1f : 0f); totalChannels = orbCl;
        }
        else if (cid == "GLACIER")
        {
            orbCf = 2f; totalChannels = 2f;
        }
        else if (cid is "COOLHEADED" or "COLD_SNAP" or "ICE_LANCE" or "HIBERNATE")
        {
            orbCf = 1f; totalChannels = 1f;
        }
        else if (cid is "ZAP" or "BALL_LIGHTNING" or "ELECTRODYNAMICS" or "LIGHTNING_ROD" or "VOLTAIC")
        {
            orbCl = cid == "ELECTRODYNAMICS" ? (card.IsUpgraded ? 3f : 2f) : 1f;
            totalChannels = orbCl;
        }
        else if (cid is "DARKNESS" or "NULL" or "SHADOW_SHIELD" or "GLASSWORK" or "REFRACT" or "CONSUMING_SHADOW" or "SPINNER")
        {
            orbCdg = (cid == "DARKNESS" && card.IsUpgraded) ? 2f : 1f;
            totalChannels = orbCdg;
        }
        else if (cid is "FUSION" or "METEOR_STRIKE" or "IGNITION")
        {
            orbCpe = 1f;
            totalChannels = cid == "METEOR_STRIKE" ? 3f : 1f;
        }

        bool evokesFront = cid is "DUALCAST" or "MULTI_CAST" or "QUADCAST" or "RECURSION";
        float willEvoke = ((totalChannels > 0f && orbsFull) || evokesFront) ? 1f : 0f;
        float frostBlkEst = orbCf * frostPassiveUnit + ((willEvoke > 0f && frontOrbKind == 2) ? frontOrbEvoke : 0f);
        float hpSaved = Math.Min(unblockedIfPass, blk + frostBlkEst + killedInc);

        bool isAttack = card.Type == CardType.Attack;
        bool isSkill = card.Type == CardType.Skill;
        bool isPower = card.Type == CardType.Power;
        bool isStatusCurse = card.Type == CardType.Status || card.Type == CardType.Curse;

        float isScaling = cid is "ECHO_FORM" or "DEFRAGMENT" or "BIASED_COGNITION" or "CAPACITOR" or
            "LOOP" or "CREATIVE_AI" or "BUFFER" or "ELECTRODYNAMICS" or "COOLANT" or "MACHINE_LEARNING" or
            "CONSUMING_SHADOW" or "HAILSTORM" or "THUNDER" or "STORM" or "SPINNER" or "SUBROUTINE" or "MODDED" ? 1f : 0f;
        float isDrawEnergy = (drawAmt > 0 || energyAmt > 0 ||
            cid is "SKIM" or "COOLHEADED" or "COMPILE_DRIVER" or "TURBO" or "OVERCLOCK" or
                   "DOUBLE_ENERGY" or "SUPERCRITICAL" or "CHARGE_BATTERY" or "REBOOT" or "SCAVENGE" or "ENERGY_SURGE" or "FUEL") ? 1f : 0f;
        float appliesDebuff = cid is "BEAM_CELL" or "GO_FOR_THE_EYES" or "BLIND" or "TRIP" or "SHOCKWAVE" ? 1f : 0f;

        float cardTier = 5.0f;
        if (CardIdMap.TryGetValue(card.Id.Entry, out int mapCid) && mapCid >= 0 && mapCid < CardBaseTierTable.Length)
            cardTier = CardBaseTierTable[mapCid];

        float pen = 0f;
        if (isSkill && enemyEnrageSum > 0f) pen += 0.5f;
        if (isAttack && enemyThornsSum > 0f) pen += 0.25f * hits;
        if (isSingleTarget && isAttack && targetThorns > 0f) pen += 0.3f * hits;

        outAct[0] = 1f; // is_play_card
        outAct[1] = 0f; // is_potion
        outAct[2] = 0f; // is_end_turn
        outAct[3] = cost / 4f;
        outAct[4] = NeuralMath.Clip(Math.Max(0f, energy - cost) / 4f, 0f, 3f);
        outAct[5] = isX ? 1f : 0f;
        outAct[6] = isAttack ? 1f : 0f;
        outAct[7] = isSkill ? 1f : 0f;
        outAct[8] = isPower ? 1f : 0f;
        outAct[9] = isStatusCurse ? 1f : 0f;
        outAct[10] = card.IsUpgraded ? 1f : 0f;
        outAct[11] = CardHasExhaust(card) ? 1f : 0f;
        outAct[12] = NeuralMath.Clip(effDmg / 40f, 0f, 5f);
        outAct[13] = NeuralMath.Clip(hits / 5f, 0f, 3f);
        outAct[14] = NeuralMath.Clip(blk / 30f, 0f, 5f);
        outAct[15] = isAoe ? 1f : 0f;
        outAct[16] = NeuralMath.Clip(orbCl / 3f, 0f, 3f);
        outAct[17] = NeuralMath.Clip(orbCf / 3f, 0f, 3f);
        outAct[18] = NeuralMath.Clip(orbCdg / 3f, 0f, 3f);
        outAct[19] = Math.Max(orbCpe, willEvoke);
        outAct[20] = isScaling;
        outAct[21] = isDrawEnergy;
        outAct[22] = appliesDebuff;
        outAct[23] = cardTier / 10f;
        outAct[24] = isSingleTarget ? NeuralMath.Clip(targetHp / 200f, 0f, 4f) : 0f;
        outAct[25] = isSingleTarget ? NeuralMath.Clip(targetInc / 50f, 0f, 4f) : 0f;
        outAct[26] = isSingleTarget ? targetMinion : 0f;
        outAct[27] = killsAny;
        outAct[28] = NeuralMath.Clip(hpSaved / 30f, 0f, 4f);
        outAct[29] = cid == "FRANTIC_ESCAPE" ? 1f : 0f;
        outAct[30] = killsAll;
        outAct[31] = NeuralMath.Clip(pen, 0f, 3f);
    }
}
