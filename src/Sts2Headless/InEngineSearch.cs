using System.Text.Json;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Context;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.Rngs;
using MegaCrit.Sts2.Core.GameActions;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Powers;
using MegaCrit.Sts2.Core.MonsterMoves.Intents;
using MegaCrit.Sts2.Core.Random;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Saves;
using MegaCrit.Sts2.Core.Saves.Runs;

namespace Sts2Headless;

public sealed class ReplayAction
{
    public string Action { get; init; } = "";
    public Dictionary<string, object?>? Args { get; init; }

    public int GetIntArg(string key, int defaultValue = -1)
    {
        if (Args == null || !Args.TryGetValue(key, out var val) || val == null)
            return defaultValue;
        try { return Convert.ToInt32(val); }
        catch { return defaultValue; }
    }

    public int[] GetIntArrayArg(string key)
    {
        if (Args == null || !Args.TryGetValue(key, out var val) || val == null)
            return Array.Empty<int>();
        if (val is int[] arr) return arr;
        if (val is int single) return new[] { single };
        var s = (val.ToString() ?? "").Trim().Trim('[', ']');
        if (string.IsNullOrWhiteSpace(s)) return Array.Empty<int>();
        var parts = s.Split(',');
        var list = new List<int>(parts.Length);
        foreach (var part in parts)
        {
            if (int.TryParse(part.Trim(), out var idx) && idx >= 0 && !list.Contains(idx))
                list.Add(idx);
        }
        return list.ToArray();
    }

    public static List<ReplayAction> ParseList(JsonElement arr)
    {
        var result = new List<ReplayAction>();
        if (arr.ValueKind != JsonValueKind.Array)
            return result;

        foreach (var item in arr.EnumerateArray())
        {
            if (item.ValueKind != JsonValueKind.Object) continue;
            var action = item.TryGetProperty("action", out var actEl) && actEl.ValueKind == JsonValueKind.String
                ? (actEl.GetString() ?? "")
                : "";
            Dictionary<string, object?>? args = null;
            if (item.TryGetProperty("args", out var argsEl) && argsEl.ValueKind == JsonValueKind.Object)
            {
                args = new Dictionary<string, object?>();
                foreach (var prop in argsEl.EnumerateObject())
                {
                    args[prop.Name] = prop.Value.ValueKind switch
                    {
                        JsonValueKind.Number => prop.Value.TryGetInt32(out var iv) ? iv :
                                                prop.Value.TryGetInt64(out var lv) ? lv : prop.Value.GetDouble(),
                        JsonValueKind.String => prop.Value.GetString(),
                        JsonValueKind.True => true,
                        JsonValueKind.False => false,
                        JsonValueKind.Null => null,
                        _ => prop.Value.ToString(),
                    };
                }
            }
            result.Add(new ReplayAction { Action = action, Args = args });
        }
        return result;
    }
}

public sealed class ReplaySequence
{
    public List<ReplayAction> Actions { get; init; } = new();
    public bool IsCompleteTurn { get; init; }

    public static List<ReplaySequence> ParseList(JsonElement arr)
    {
        var result = new List<ReplaySequence>();
        if (arr.ValueKind != JsonValueKind.Array)
            return result;
        foreach (var item in arr.EnumerateArray())
        {
            if (item.ValueKind != JsonValueKind.Object) continue;
            var acts = item.TryGetProperty("actions", out var aEl)
                ? ReplayAction.ParseList(aEl)
                : new List<ReplayAction>();
            bool isComplete = item.TryGetProperty("is_complete_turn", out var cEl)
                && cEl.ValueKind == JsonValueKind.True;
            result.Add(new ReplaySequence { Actions = acts, IsCompleteTurn = isComplete });
        }
        return result;
    }
}

public partial class RunSimulator
{
    private sealed class CachedCombatCheckpoint
    {
        public required string RunSaveJson { get; init; }
        public required string SnapshotKind { get; init; }
        public required bool FastMode { get; init; }
        public required string Lang { get; init; }
        public string? PendingCardsB64 { get; init; }
        public int SavedGoldBeforeCombat { get; init; }
        public string? EncounterId { get; init; }
        public string? PreEntryMode { get; init; }
        public int? PreEntryCol { get; init; }
        public int? PreEntryRow { get; init; }
        public int? AutoEventOptionIndex { get; init; }
        public string? DirectRoomType { get; init; }
        public string? DirectEventId { get; init; }
        public bool DirectEventPreFinished { get; init; }
        public bool IsInitialNeow { get; init; }
        public required List<ReplayAction> Transitions { get; init; }
    }
    private static readonly RunRngType[] CombatRngTypes =
    {
        RunRngType.Shuffle,
        RunRngType.CombatCardGeneration,
        RunRngType.CombatPotionGeneration,
        RunRngType.CombatCardSelection,
        RunRngType.CombatEnergyCosts,
        RunRngType.CombatTargets,
        RunRngType.MonsterAi,
        RunRngType.CombatOrbs,
        RunRngType.Niche,
    };

    private static readonly object _neuralModelsLock = new();
    private static bool _neuralModelsLoaded;
    private static RichAzNetEnsemble? _richAzNet;
    private static InRustAzNet? _inRustAzNet;

    private CachedCombatCheckpoint? _cachedCheckpoint;

    private static void EnsureNeuralModelsLoaded()
    {
        if (_neuralModelsLoaded) return;
        lock (_neuralModelsLock)
        {
            if (_neuralModelsLoaded) return;
            try
            {
                _richAzNet = RichAzNetEnsemble.LoadFromEnv();
            }
            catch (Exception ex)
            {
                Console.Error.WriteLine($"[WARN] RichAzNetEnsemble.LoadFromEnv failed: {ex.Message}");
                _richAzNet = null;
            }
            try
            {
                _inRustAzNet = InRustAzNet.LoadFromEnv();
            }
            catch (Exception ex)
            {
                Console.Error.WriteLine($"[WARN] InRustAzNet.LoadFromEnv failed: {ex.Message}");
                _inRustAzNet = null;
            }
            _neuralModelsLoaded = true;
        }
    }

    /// <summary>
    /// Parse SaveState envelope + SerializableRun ONCE in memory alongside room-entry transitions
    /// so repeated CRN rollouts perform zero JSON parsing.
    /// </summary>
    public Dictionary<string, object?> CacheCombatCheckpoint(string stateJson, List<ReplayAction> transitions)
    {
        try
        {
            if (string.IsNullOrWhiteSpace(stateJson))
                return Error("cache_combat_checkpoint requires non-empty 'state_json'");

            EnsureModelDbInitialized();

            string runSaveJson = stateJson;
            string snapshotKind = "map";
            bool savedFastMode = true;
            string effectiveLang = _loc.Lang;
            string? pendingCardsB64 = null;
            int savedGoldBeforeCombat = 0;
            string? encounterId = null;
            string? preEntryMode = null;
            int? preEntryCol = null;
            int? preEntryRow = null;
            int? autoEventOptionIndex = null;
            string? directRoomType = null;
            string? directEventId = null;
            bool directEventPreFinished = false;

            using (var doc = JsonDocument.Parse(stateJson))
            {
                var root = doc.RootElement;
                if (root.TryGetProperty("run_save", out var rsEl) && rsEl.ValueKind == JsonValueKind.String)
                {
                    runSaveJson = rsEl.GetString() ?? "";
                    if (root.TryGetProperty("snapshot_kind", out var skEl) && skEl.ValueKind == JsonValueKind.String)
                        snapshotKind = skEl.GetString() ?? "map";
                    if (root.TryGetProperty("fast_mode", out var fmEl))
                        savedFastMode = fmEl.ValueKind == JsonValueKind.True;
                    if (root.TryGetProperty("lang", out var lgEl) && lgEl.ValueKind == JsonValueKind.String)
                        effectiveLang = lgEl.GetString() ?? "en";
                    if (root.TryGetProperty("pending_cards_b64", out var pcEl) && pcEl.ValueKind == JsonValueKind.String)
                        pendingCardsB64 = pcEl.GetString();
                    if (root.TryGetProperty("gold_before_combat", out var gbcEl) && gbcEl.ValueKind == JsonValueKind.Number)
                        savedGoldBeforeCombat = gbcEl.GetInt32();
                    if (root.TryGetProperty("encounter_id", out var encEl) && encEl.ValueKind == JsonValueKind.String)
                        encounterId = encEl.GetString();
                    if (root.TryGetProperty("pre_entry_mode", out var pmEl) && pmEl.ValueKind == JsonValueKind.String)
                        preEntryMode = pmEl.GetString();
                    if (root.TryGetProperty("pre_entry_col", out var pcolEl) && pcolEl.ValueKind == JsonValueKind.Number)
                        preEntryCol = pcolEl.GetInt32();
                    if (root.TryGetProperty("pre_entry_row", out var prowEl) && prowEl.ValueKind == JsonValueKind.Number)
                        preEntryRow = prowEl.GetInt32();
                    if (root.TryGetProperty("auto_event_option_index", out var aeoEl) && aeoEl.ValueKind == JsonValueKind.Number)
                        autoEventOptionIndex = aeoEl.GetInt32();
                    if (root.TryGetProperty("room_type", out var rtEl) && rtEl.ValueKind == JsonValueKind.String)
                        directRoomType = rtEl.GetString();
                    if (root.TryGetProperty("event_id", out var evEl) && evEl.ValueKind == JsonValueKind.String)
                        directEventId = evEl.GetString();
                    if (root.TryGetProperty("event_is_pre_finished", out var epfEl))
                        directEventPreFinished = epfEl.ValueKind == JsonValueKind.True;
                }
            }

            // Validate save JSON once up front; RestoreCachedCombat parses fresh per restore so
            // RunState.FromSerializable / SetUpSavedSingleplayer can never mutate cached state.
            var readResult = SaveManager.FromJson<SerializableRun>(runSaveJson);
            if (!readResult.Success || readResult.SaveData == null)
                return Error($"cache_combat_checkpoint failed to parse save: {readResult.Status} {readResult.ErrorMessage}");

            _cachedCheckpoint = new CachedCombatCheckpoint
            {
                RunSaveJson = runSaveJson,
                SnapshotKind = snapshotKind,
                FastMode = savedFastMode,
                Lang = effectiveLang,
                PendingCardsB64 = pendingCardsB64,
                SavedGoldBeforeCombat = savedGoldBeforeCombat,
                EncounterId = encounterId,
                PreEntryMode = preEntryMode,
                PreEntryCol = preEntryCol,
                PreEntryRow = preEntryRow,
                AutoEventOptionIndex = autoEventOptionIndex,
                DirectRoomType = directRoomType,
                DirectEventId = directEventId,
                DirectEventPreFinished = directEventPreFinished,
                IsInitialNeow = IsInitialNeowSave(runSaveJson),
                Transitions = new List<ReplayAction>(transitions),
            };
            return new Dictionary<string, object?>
            {
                ["type"] = "ok",
                ["cmd"] = "cache_combat_checkpoint",
            };
        }
        catch (Exception ex)
        {
            return ErrorWithTrace("cache_combat_checkpoint failed", ex);
        }
    }

    /// <summary>
    /// Restore cached SerializableRun in-memory (zero JSON parsing), replay room-entry transitions,
    /// and deterministically replay combat history actions up to the current decision point.
    /// </summary>
    private string? _lastRestoreFailReason;

    private bool RestoreCachedCombat(List<ReplayAction> history)
    {
        _lastRestoreFailReason = null;
        var ckpt = _cachedCheckpoint;
        if (ckpt == null)
        {
            _lastRestoreFailReason = "no_ckpt";
            return false;
        }
        CleanUp();
        _fastMode = true;
        _suppressLogs = true;
        _loc.Lang = ckpt.Lang;
        EnsureModelDbInitialized();
        SetEngineLogLevel(true);

        var readResult = SaveManager.FromJson<SerializableRun>(ckpt.RunSaveJson);
        if (!readResult.Success || readResult.SaveData == null)
        {
            _lastRestoreFailReason = $"from_json:{readResult.Status}";
            return false;
        }
        var save = readResult.SaveData;

        _runState = RunState.FromSerializable(save);
        if (_runState == null || _runState.Players.Count == 0)
        {
            _lastRestoreFailReason = "from_serializable_null";
            return false;
        }
        _combatTurnTimedOut = false;
        _pendingEventOptionTask = null;
        _pendingShopPurchaseTask = null;
        _pendingTreasureTask = null;
        _pendingRestSiteTask = null;
        ResetRoomTracking(_runState.Players[0]);

        RunManager.Instance.SetUpSavedSingleplayer(_runState, save).GetAwaiter().GetResult();
        SetBackingField(RunManager.Instance, "ShouldSave", false);
        RunManager.Instance.CombatStateSynchronizer.IsDisabled = true;
        LocalContext.NetId = RunManager.Instance.NetService.NetId;

        EnsureCombatEventsRegistered();
        RunManager.Instance.CardSelectorStack.UseSelector(_runState.Players[0], _cardSelector);
        LocPatches._bundleSimRef = this;

        RunManager.Instance.Launch();
        var player = _runState.Players[0];

        if (ckpt.SnapshotKind == "pre_entry")
        {
            if (ckpt.PreEntryMode == "act0")
            {
                CapturePreRoomEntry("act0");
                RunManager.Instance.EnterAct(0, doTransition: false).GetAwaiter().GetResult();
                _syncCtx.Pump();
                WaitForActionExecutor();
            }
            else if (ckpt.PreEntryMode == "next_act")
            {
                RunManager.Instance.GenerateMap().GetAwaiter().GetResult();
                _syncCtx.Pump();
                _runState.ActFloor = _runState.VisitedMapCoords.Count;
                CapturePreRoomEntry("next_act");
                RunManager.Instance.EnterNextAct().GetAwaiter().GetResult();
                _syncCtx.Pump();
                WaitForActionExecutor();
            }
            else if (ckpt.PreEntryMode == "coord" && ckpt.PreEntryCol.HasValue && ckpt.PreEntryRow.HasValue)
            {
                RunManager.Instance.GenerateMap().GetAwaiter().GetResult();
                _syncCtx.Pump();
                _runState.ActFloor = _runState.VisitedMapCoords.Count;
                var coord = new MapCoord((byte)ckpt.PreEntryCol.Value, (byte)ckpt.PreEntryRow.Value);
                CapturePreRoomEntry("coord", ckpt.PreEntryCol.Value, ckpt.PreEntryRow.Value);
                RunManager.Instance.EnterMapCoord(coord).GetAwaiter().GetResult();
                _syncCtx.Pump();
                WaitForActionExecutor();
            }
            else
            {
                RunManager.Instance.GenerateMap().GetAwaiter().GetResult();
                _syncCtx.Pump();
                _runState.ActFloor = _runState.VisitedMapCoords.Count;
            }

            if (ckpt.AutoEventOptionIndex.HasValue && _runState.CurrentRoom is EventRoom)
            {
                DoChooseOption(player, new Dictionary<string, object?> { ["option_index"] = ckpt.AutoEventOptionIndex.Value });
            }
        }
        else if (ckpt.SnapshotKind == "card_reward")
        {
            RunManager.Instance.GenerateMap().GetAwaiter().GetResult();
            _syncCtx.Pump();
            _runState.ActFloor = _runState.VisitedMapCoords.Count;

            EncounterModel encModel = !string.IsNullOrEmpty(ckpt.EncounterId)
                ? SaveUtil.EncounterOrDeprecated(ModelId.Deserialize(ckpt.EncounterId)).ToMutable()
                : _runState.Act.AllRegularEncounters.First().ToMutable();

            var combatRoom = new CombatRoom(encModel, _runState);
            combatRoom.MarkPreFinished();
            _runState.PushRoom(combatRoom);

            if (!string.IsNullOrEmpty(ckpt.PendingCardsB64))
            {
                var serializableCards = DecodeCardListPacket(ckpt.PendingCardsB64);
                var cardModels = serializableCards.Select(sc => _runState.LoadCard(sc, player)).ToList();
                var rerollOpts = new CardCreationOptions(
                    Array.Empty<CardPoolModel>(),
                    CardCreationSource.Encounter,
                    CardRarityOddsType.Uniform);
                _pendingCardReward = new CardReward(cardModels, CardCreationSource.Encounter, player, rerollOpts);
                _pendingRewards = new List<Reward> { _pendingCardReward };
                _rewardsProcessed = false;
                _goldBeforeCombat = ckpt.SavedGoldBeforeCombat;
            }
        }
        else if (ckpt.SnapshotKind == "room_direct")
        {
            RunManager.Instance.GenerateMap().GetAwaiter().GetResult();
            _syncCtx.Pump();
            _runState.ActFloor = _runState.VisitedMapCoords.Count;
            int savedHp = save.Players[0].CurrentHp;
            int savedMaxHp = save.Players[0].MaxHp;
            int savedGold = save.Players[0].Gold;

            AbstractRoom? directRoom = ckpt.DirectRoomType switch
            {
                "Shop" => new MerchantRoom(),
                "RestSite" => new RestSiteRoom(),
                "Event" when !string.IsNullOrEmpty(ckpt.DirectEventId) =>
                    CreateRestoredEventRoom(ckpt.DirectEventId, ckpt.DirectEventPreFinished),
                _ => new MapRoom(),
            };
            if (directRoom != null)
            {
                RunManager.Instance.EnterRoom(directRoom).GetAwaiter().GetResult();
                _syncCtx.Pump();
                WaitForActionExecutor();
            }
            if (player.Creature != null)
            {
                SetField(player.Creature, "_maxHp", savedMaxHp);
                SetField(player.Creature, "_currentHp", savedHp);
            }
            player.Gold = savedGold;
        }
        else
        {
            RunManager.Instance.GenerateMap().GetAwaiter().GetResult();
            _syncCtx.Pump();
            _runState.ActFloor = _runState.VisitedMapCoords.Count;
            if (ckpt.IsInitialNeow && _runState.Map?.StartingMapPoint != null)
            {
                RunManager.Instance.EnterMapCoord(_runState.Map.StartingMapPoint.coord).GetAwaiter().GetResult();
                _syncCtx.Pump();
            }
            else if (_runState.CurrentRoom == null)
            {
                _runState.PushRoom(new MapRoom());
            }
        }

        // Replay pre-combat room-entry transitions
        for (int i = 0; i < ckpt.Transitions.Count; i++)
        {
            if (!ExecuteReplayAction(player, ckpt.Transitions[i], isTransition: true))
            {
                _lastRestoreFailReason = $"trans[{i}]:{ckpt.Transitions[i].Action}";
                return false;
            }
        }

        if (CombatManager.Instance.IsInProgress && !IsPlayPhase() && !HasPendingSelection)
            SpinWaitForCombatStable();

        // Deterministically replay combat history up to the current decision point
        for (int i = 0; i < history.Count; i++)
        {
            if (!ExecuteReplayAction(player, history[i], isTransition: false))
            {
                var handNames = player.PlayerCombatState?.Hand?.Cards != null
                    ? string.Join(",", player.PlayerCombatState.Hand.Cards.Select((c, idx) => $"{idx}:{c.Id.Entry}({c.EnergyCost?.GetResolved()})"))
                    : "null";
                _lastRestoreFailReason = $"hist[{i}]:{history[i].Action}(ci={history[i].GetIntArg("card_index")},ti={history[i].GetIntArg("target_index")}) pending={HasPendingSelection} E={player.PlayerCombatState?.Energy} R={CombatManager.Instance.DebugOnlyGetState()?.RoundNumber} hand=[{handNames}]";
                return false;
            }
        }

        if (CombatManager.Instance.IsInProgress && !IsPlayPhase() && !HasPendingSelection)
            SpinWaitForCombatStable();

        return CombatManager.Instance.IsInProgress &&
               player.Creature != null &&
               !player.Creature.IsDead &&
               CombatManager.Instance.DebugOnlyGetState() != null;
    }

    private static ulong SplitMix64Next(ref ulong state)
    {
        ulong z = state += 0x9E3779B97F4A7C15UL;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
        return z ^ (z >> 31);
    }

    /// <summary>
    /// Reseed all combat RunRngType streams and Fisher-Yates shuffle DrawPile._cards in-place
    /// with a deterministic SplitMix64 RNG seeded from rolloutSeed (never re-triggering Innate hooks).
    /// </summary>
    private void ReshuffleAndReseedMidCombat(ulong rolloutSeed)
    {
        if (_runState == null) return;

        var fresh = new RunRngSet($"crn_{rolloutSeed:X16}");
        for (int i = 0; i < CombatRngTypes.Length; i++)
        {
            var rt = CombatRngTypes[i];
            _runState.Rng.GetRng(rt).LoadFromSerializable(fresh.GetRng(rt).ToSerializable());
        }

        // Reseed PlayerRngSet too so deck reshuffles & player-side combat RNG use the CRN seed!
        for (int pi = 0; pi < _runState.Players.Count; pi++)
        {
            var p = _runState.Players[pi];
            if (p?.PlayerRng == null) continue;
            var freshPlayerRng = new PlayerRngSet(fresh.Seed + (ulong)pi);
            foreach (PlayerRngType pRngType in Enum.GetValues<PlayerRngType>())
            {
                p.PlayerRng.GetRng(pRngType).LoadFromSerializable(freshPlayerRng.GetRng(pRngType).ToSerializable());
            }
        }

        // Also reseed any independent per-monster RNG stream so enemy AI randomness uses the CRN seed.
        var combatState = CombatManager.Instance.DebugOnlyGetState();
        var sharedAiRng = _runState.Rng.GetRng(RunRngType.MonsterAi);
        if (combatState?.Enemies != null)
        {
            int ei = 0;
            foreach (var enemy in combatState.Enemies)
            {
                var mRng = enemy?.Monster?.Rng;
                if (mRng != null && !ReferenceEquals(mRng, sharedAiRng))
                {
                    var mFresh = new RunRngSet($"crn_{rolloutSeed:X16}_m{ei}");
                    mRng.LoadFromSerializable(mFresh.GetRng(RunRngType.MonsterAi).ToSerializable());
                }
                ei++;
            }
        }

        var pcs = _runState.Players[0].PlayerCombatState;
        if (pcs?.DrawPile != null)
        {
            var drawList = GetBackingList<CardModel>(pcs.DrawPile, "_cards");
            if (drawList != null && drawList.Count > 1)
            {
                ulong shState = rolloutSeed ^ 0xA5A5A5A5A5A5A5A5UL;
                for (int i = drawList.Count - 1; i > 0; i--)
                {
                    int j = (int)(SplitMix64Next(ref shState) % (ulong)(i + 1));
                    (drawList[i], drawList[j]) = (drawList[j], drawList[i]);
                }
            }
        }
    }

    /// <summary>
    /// Evaluate deduplicated combat candidates across CRN seeds in-engine with zero JSON overhead.
    /// </summary>
    public Dictionary<string, object?> EvalCombatCandidates(
        List<ReplayAction> history,
        List<ReplayAction> candidates,
        List<ulong> crnSeeds,
        int horizon,
        int act,
        int floor,
        int roomType,
        int bossId,
        float richAzW,
        float richHpW,
        float richRunW,
        float azPolW,
        int potionsUsedThisCombat = 0)
    {
        if (_cachedCheckpoint == null)
            return Error("No cached combat checkpoint; call cache_combat_checkpoint first");

        EnsureNeuralModelsLoaded();

        bool prevFastMode = _fastMode;
        bool prevSuppressLogs = _suppressLogs;
        _fastMode = true;
        _suppressLogs = true;
        SetEngineLogLevel(true);

        try
        {
            int effHorizon = Math.Max(0, horizon);
            float richMaxBonus = ComputeRichMaxBonus(richAzW, richHpW, richRunW);
            long rpcDeadline = Environment.TickCount64 + 25_000;
            var results = new List<Dictionary<string, object?>>(candidates.Count);
            for (int cIdx = 0; cIdx < candidates.Count; cIdx++)
            {
                var cand = candidates[cIdx];
                double sumScore = 0.0;
                int count = 0;
                int wins = 0;
                int errors = 0;
                string? firstError = null;
                int lethalCount = 0;
                int minLethalHp = int.MaxValue;

                for (int sIdx = 0; sIdx < crnSeeds.Count; sIdx++)
                {
                    if (Environment.TickCount64 >= rpcDeadline && count > 0)
                        break;
                    ulong seed = crnSeeds[sIdx];
                    try
                    {
                        if (!RestoreCachedCombat(history))
                        {
                            errors++;
                            firstError ??= $"restore_failed:{_lastRestoreFailReason}";
                            continue;
                        }

                        var player = _runState!.Players[0];
                        var preCs = CombatManager.Instance.DebugOnlyGetState();
                        if (preCs == null || player.Creature == null || player.Creature.IsDead)
                        {
                            errors++;
                            firstError ??= "pre_state_invalid";
                            continue;
                        }

                        if (HasPendingSelection && cand.Action != "select_cards" && cand.Action != "card_select" && cand.Action != "skip_select")
                        {
                            AutoResolvePendingSelections(player, preCs);
                            preCs = CombatManager.Instance.DebugOnlyGetState();
                            if (preCs == null || player.Creature == null || player.Creature.IsDead)
                            {
                                errors++;
                                firstError ??= "pre_state_invalid_after_sel";
                                continue;
                            }
                        }

                        int rootWeightedEhp = SumWeightedEnemyHp(preCs);
                        int rootMaxSteam = GetMaxSteamEruption(preCs, out _);
                        int rootMaxAsleep = GetMaxAsleepBoss(preCs);
                        int curPotsUsed = potionsUsedThisCombat;
                        bool rolloutPotUsed = false;

                        float potionCost = 0f;
                        if (cand.Action == "use_potion")
                        {
                            potionCost = ComputePotionConservationCost(
                                preCs, player, cand.GetIntArg("potion_index", -1),
                                act, roomType, potionsUsedThisCombat);
                            curPotsUsed++;
                        }

                        ReshuffleAndReseedMidCombat(seed);

                        bool candOk = ExecuteCandidateAction(player, cand);
                        if (!candOk)
                        {
                            errors++;
                            var hNames = player.PlayerCombatState?.Hand?.Cards != null
                                ? string.Join(",", player.PlayerCombatState.Hand.Cards.Select((c, idx) => $"{idx}:{c.Id.Entry}"))
                                : "null";
                            firstError ??= $"cand_failed:{cand.Action}(ci={cand.GetIntArg("card_index")},ti={cand.GetIntArg("target_index")}) E={player.PlayerCombatState?.Energy} hand=[{hNames}]";
                            continue;
                        }

                        // Resolve any card_select prompt opened by the candidate cleanly in-process
                        if (HasPendingSelection)
                            AutoResolvePendingSelections(player, CombatManager.Instance.DebugOnlyGetState());

                        // Check immediate combat end (lethal or self-kill)
                        if (IsCombatVictory(player, CombatManager.Instance.DebugOnlyGetState()))
                        {
                            int hp = Math.Max(0, player.Creature?.CurrentHp ?? 0);
                            lethalCount++;
                            if (hp < minLethalHp) minLethalHp = hp;
                            float sc = ScoreVictory(hp, 0, roomType, richMaxBonus) + 5f - potionCost;
                            if (!float.IsFinite(sc)) { errors++; continue; }
                            sumScore += sc;
                            count++;
                            wins++;
                            continue;
                        }

                        if (IsPlayerDefeated(player))
                        {
                            var deadCs = CombatManager.Instance.DebugOnlyGetState();
                            int remEhp = SumWeightedEnemyHp(deadCs);
                            float sc = ScoreDefeat(1, effHorizon, roomType, bossId, deadCs, remEhp, rootWeightedEhp, player) - potionCost;
                            if (!float.IsFinite(sc)) { errors++; continue; }
                            sumScore += sc;
                            count++;
                            continue;
                        }

                        int turnsTaken = 0;
                        bool endedDuringRollout = false;
                        float t1EotScore = 0f;
                        bool hasT1Eot = false;
                        if (cand.Action != "end_turn")
                        {
                            RolloutPlayTurn(player, act, floor, roomType, bossId, azPolW, turnAlreadyPlayedCard: cand.Action == "play_card");
                            if (IsCombatVictory(player, CombatManager.Instance.DebugOnlyGetState()))
                            {
                                int hp0 = Math.Max(0, player.Creature?.CurrentHp ?? 0);
                                lethalCount++;
                                if (hp0 < minLethalHp) minLethalHp = hp0;
                                endedDuringRollout = true;
                            }
                            else if (IsPlayerDefeated(player))
                            {
                                endedDuringRollout = true;
                            }
                            else
                            {
                                if (HasPendingSelection)
                                    AutoResolvePendingSelections(player, CombatManager.Instance.DebugOnlyGetState());

                                bool turnEnded = FastEndTurn(player);
                                turnsTaken = 1;
                                if (HasPendingSelection)
                                    AutoResolvePendingSelections(player, CombatManager.Instance.DebugOnlyGetState());
                                if (!turnEnded)
                                    endedDuringRollout = true;
                            }
                        }
                        else
                        {
                            turnsTaken = 1;
                        }

                        // Capture lightweight Turn-1 EOT prior (with WaterfallGiant race & Lagavulin sleep guards)
                        if (!endedDuringRollout)
                        {
                            var t1Cs = CombatManager.Instance.DebugOnlyGetState();
                            if (t1Cs != null && !IsCombatVictory(player, t1Cs) && !IsPlayerDefeated(player))
                            {
                                t1EotScore = ScoreOngoingHorizon(
                                    t1Cs, player, act, floor, roomType, bossId,
                                    0f, 0f, 0f);
                                if (rootMaxSteam > 0)
                                {
                                    int t1Rem = SumWeightedEnemyHp(t1Cs);
                                    int dmgProg = Math.Max(0, rootWeightedEhp - t1Rem);
                                    float raceW = rootMaxSteam >= 32 ? 7.5f : (rootMaxSteam >= 20 ? 5.0f : 3.0f);
                                    t1EotScore += dmgProg * raceW;
                                }
                                if (rootMaxAsleep >= 2)
                                {
                                    int curAsleep = GetMaxAsleepBoss(t1Cs);
                                    if (curAsleep == 0)
                                        t1EotScore -= 380f * (rootMaxAsleep - 1);
                                }
                                hasT1Eot = float.IsFinite(t1EotScore);
                            }
                        }
                        // Additional `horizon` turns (+2 extension while WaterfallGiant is AboutToBlow so explosion resolves!)
                        for (int t = 0;
                             (t < effHorizon || (t < effHorizon + 2 && HasAboutToBlowEnemy(CombatManager.Instance.DebugOnlyGetState())))
                             && !endedDuringRollout;
                             t++)
                        {
                            var stepCs = CombatManager.Instance.DebugOnlyGetState();
                            if (IsCombatVictory(player, stepCs) || IsPlayerDefeated(player))
                                break;

                            if (HasPendingSelection)
                            {
                                AutoResolvePendingSelections(player, stepCs);
                                stepCs = CombatManager.Instance.DebugOnlyGetState();
                            }

                            if (IsCombatVictory(player, stepCs) || IsPlayerDefeated(player))
                                break;

                            // Fair rollout potion accounting on Turn 2+ (Boss/Elite), matching rust_sim::try_use_rollout_potion
                            if (roomType >= 1 && !rolloutPotUsed && stepCs != null)
                            {
                                float rPotCost = TryUseRolloutPotion(
                                    player, stepCs, act, roomType, t, curPotsUsed, ref rolloutPotUsed);
                                if (rolloutPotUsed)
                                {
                                    potionCost += rPotCost;
                                    curPotsUsed++;
                                    if (HasPendingSelection)
                                        AutoResolvePendingSelections(player, CombatManager.Instance.DebugOnlyGetState());
                                    if (IsCombatVictory(player, CombatManager.Instance.DebugOnlyGetState()) || IsPlayerDefeated(player))
                                        break;
                                }
                            }

                            RolloutPlayTurn(player, act, floor, roomType, bossId, azPolW, turnAlreadyPlayedCard: false);

                            if (IsCombatVictory(player, CombatManager.Instance.DebugOnlyGetState()) || IsPlayerDefeated(player))
                                break;

                            if (HasPendingSelection)
                                AutoResolvePendingSelections(player, CombatManager.Instance.DebugOnlyGetState());

                            if (!FastEndTurn(player))
                                break;

                            turnsTaken++;

                            if (HasPendingSelection)
                                AutoResolvePendingSelections(player, CombatManager.Instance.DebugOnlyGetState());
                        }

                        var finalCs = CombatManager.Instance.DebugOnlyGetState();
                        float finalScore;
                        if (IsCombatVictory(player, finalCs))
                        {
                            int hp = Math.Max(0, player.Creature?.CurrentHp ?? 0);
                            finalScore = ScoreVictory(hp, turnsTaken, roomType, richMaxBonus) - potionCost;
                            if (hasT1Eot)
                                finalScore += 0.02f * t1EotScore;
                            wins++;
                        }
                        else if (IsPlayerDefeated(player))
                        {
                            int remEhp = SumWeightedEnemyHp(finalCs);
                            int effTurns = Math.Max(1, turnsTaken);
                            finalScore = ScoreDefeat(effTurns, effHorizon, roomType, bossId, finalCs, remEhp, rootWeightedEhp, player) - potionCost;
                            if (hasT1Eot && effTurns >= 2)
                                finalScore += 0.06f * t1EotScore;
                        }
                        else
                        {
                            finalScore = ScoreOngoingHorizon(
                                finalCs, player, act, floor, roomType, bossId,
                                richAzW, richHpW, richRunW) - potionCost;
                            if (hasT1Eot)
                                finalScore += 0.12f * t1EotScore;
                        }
                        if (!float.IsFinite(finalScore))
                        {
                            errors++;
                            continue;
                        }

                        sumScore += finalScore;
                        count++;
                    }
                    catch (Exception ex)
                    {
                        errors++;
                        firstError ??= $"ex:{ex.GetType().Name}:{ex.Message}";
                    }
                }

                bool isLethal = count > 0 && lethalCount == count;
                var row = new Dictionary<string, object?>
                {
                    ["candidate_idx"] = cIdx,
                    ["sum_score"] = sumScore,
                    ["mean_score"] = count > 0 ? sumScore / count : 0.0,
                    ["count"] = count,
                    ["wins"] = wins,
                    ["lethal"] = isLethal,
                    ["lethal_hp"] = isLethal ? minLethalHp : 0,
                    ["errors"] = errors,
                };
                if (firstError != null)
                    row["first_error"] = firstError;
                results.Add(row);
            }

            return new Dictionary<string, object?>
            {
                ["type"] = "eval_combat_candidates_result",
                ["results"] = results,
            };
        }
        finally
        {
            _fastMode = prevFastMode;
            _suppressLogs = prevSuppressLogs;
            SetEngineLogLevel(prevFastMode);
        }
    }

    // ─── Stage-1 Complete-Turn Beam Search & Stage-2 Sequence CRN Rollouts ───

    private sealed class BeamStepSnapshot
    {
        public int Round;
        public int Energy;
        public int PlayerHp;
        public List<string> HandIds = new();
        public List<int> EnemyHps = new();

        public Dictionary<string, object?> ToDict() => new()
        {
            ["round"] = Round,
            ["energy"] = Energy,
            ["player_hp"] = PlayerHp,
            ["hand_ids"] = HandIds,
            ["enemy_hps"] = EnemyHps,
        };
    }

    private sealed class BeamFollowUp
    {
        public required ReplayAction Action;
        public float Priority;
        public bool IsCommutative;
        public string CommKey = "";
    }

    private sealed class BeamNode
    {
        public List<ReplayAction> Actions = new();
        public List<BeamStepSnapshot> StepStates = new();
        public List<BeamFollowUp> NextActions = new();
        public bool IsCompleteTurn;
        public bool HadRandomTarget;
        public float EotScore;
        public ulong EotSig;
        public ulong MidSig;
        public int PotionsUsed;
        public float PotionCostAccum;
        public string LastCommKey = "";
        public int LethalHp;
    }

    private static BeamStepSnapshot CaptureBeamStepSnapshot(CombatState? cs, Player player)
    {
        var snap = new BeamStepSnapshot
        {
            Round = cs?.RoundNumber ?? 0,
            Energy = player.PlayerCombatState?.Energy ?? 0,
            PlayerHp = player.Creature?.CurrentHp ?? 0,
        };
        var hand = player.PlayerCombatState?.Hand?.Cards;
        if (hand != null)
        {
            snap.HandIds = new List<string>(hand.Count);
            for (int i = 0; i < hand.Count; i++)
                snap.HandIds.Add((hand[i]?.Id?.Entry ?? "").ToUpperInvariant());
        }
        if (cs?.Enemies != null)
        {
            for (int i = 0; i < cs.Enemies.Count; i++)
            {
                var e = cs.Enemies[i];
                if (e != null && e.IsAlive && e.CurrentHp > 0)
                    snap.EnemyHps.Add(e.CurrentHp);
            }
        }
        return snap;
    }

    private static Dictionary<string, object?> SerializeReplayAction(ReplayAction act) => new()
    {
        ["action"] = act.Action,
        ["args"] = act.Args ?? new Dictionary<string, object?>(),
    };

    private static bool IsEngineStallCard(string idUpper) => idUpper == "ROLLING_BOULDER";

    private static bool IsStrictlyCommutativeCard(string idUpper) => idUpper is
        "STRIKE_DEFECT" or "DEFEND_DEFECT" or "LEAP" or "BOOT_SEQUENCE" or
        "CHARGE_BATTERY" or "STEAM_BARRIER" or "CLAW";

    private static bool HasPlayerPowerSubstr(Player player, string substrUpper)
    {
        if (player.Creature?.Powers == null) return false;
        foreach (var pw in player.Creature.Powers)
        {
            if (pw != null && pw.Amount > 0 && pw.Id.Entry.ToUpperInvariant().Contains(substrUpper))
                return true;
        }
        return false;
    }

    private static bool HasRandomLightningAgainstMulti(CombatState? cs, Player player)
    {
        if (cs == null) return false;
        int aliveCnt = 0;
        if (cs.Enemies != null)
        {
            foreach (var e in cs.Enemies)
                if (e != null && e.IsAlive && e.CurrentHp > 0 && e.CurrentHp < 999999) aliveCnt++;
        }
        if (aliveCnt <= 1) return false;
        if (HasPlayerPowerSubstr(player, "ELECTRODYNAMICS")) return false;
        var orbs = player.PlayerCombatState?.OrbQueue?.Orbs;
        if (orbs == null) return false;
        for (int i = 0; i < orbs.Count; i++)
        {
            var o = orbs[i];
            if (o != null && o.GetType().Name.Contains("Lightning", StringComparison.OrdinalIgnoreCase))
                return true;
        }
        return false;
    }

    /// <summary>
    /// Fair-play classifier: returns true if `act` draws from draw pile, opens card selection/discovery,
    /// generates random cards, or otherwise branches stochastically (must NOT expand deterministically behind it!).
    /// Also sets `isRandomTarget` when damage/evoke targeting uses RNG against 2+ alive enemies.
    /// </summary>
    private static bool IsBranchingOrRandomAction(
        Player player,
        CombatState? cs,
        ReplayAction act,
        out bool isRandomTarget)
    {
        isRandomTarget = false;
        var pcs = player.PlayerCombatState;
        int aliveCnt = 0;
        if (cs?.Enemies != null)
        {
            foreach (var e in cs.Enemies)
                if (e != null && e.IsAlive && e.CurrentHp > 0 && e.CurrentHp < 999999) aliveCnt++;
        }

        if (act.Action == "use_potion")
        {
            var potions = player.Potions?.ToList();
            int pi = act.GetIntArg("potion_index", -1);
            if (potions == null || pi < 0 || pi >= potions.Count || potions[pi] == null)
                return true;
            string pid = potions[pi]!.Id.Entry.ToUpperInvariant();
            if (pid.Contains("SWIFT") || pid.Contains("GAMBLER") || pid.Contains("DISTILLED_CHAOS") ||
                pid.Contains("ATTACK_POTION") || pid.Contains("SKILL_POTION") || pid.Contains("POWER_POTION") ||
                pid.Contains("COLORLESS_POTION") || pid.Contains("LIQUID_MEMORIES") || pid.Contains("SNECKO") ||
                pid.Contains("ENTROPIC") || pid.Contains("CHAOS") || pid.Contains("DISCOVERY") ||
                pid.Contains("BOTTLED_MIRACLE") || pid.Contains("CUNNING"))
                return true;
            return false;
        }

        if (act.Action != "play_card" || pcs == null)
            return false;

        int ci = act.GetIntArg("card_index", -1);
        var hand = pcs.Hand?.Cards;
        if (hand == null || ci < 0 || ci >= hand.Count)
            return true;

        var card = hand[ci];
        string cid = card.Id.Entry.ToUpperInvariant();

        // Known draw / discovery / card-select / random-generation cards
        if (cid is "COOLHEADED" or "SKIM" or "COMPILE_DRIVER" or "SWEEPING_BEAM" or "FTL" or
            "OVERCLOCK" or "REBOOT" or "FLASH_OF_STEEL" or "FINESSE" or "DEEP_BREATH" or
            "IMPATIENCE" or "MASTER_OF_STRATEGY" or "VIOLENCE" or "SECRET_TECHNIQUE" or
            "SECRET_WEAPON" or "SEEK" or "ADAPTIVE_THINKING" or "SCAVENGE" or "ADRENALINE" or
            "FISSION" or "SCRAPE" or "WHITE_NOISE" or "CHAOS" or "DISCOVERY" or
            "JACK_OF_ALL_TRADES" or "TRANSMUTATION" or "METAMORPHOSIS" or "CHRYSALIS" or
            "HOLOGRAM" or "RECYCLE" or "ARMAMENTS" or "PURITY" or "FORETHOUGHT" or
            "THINKING_AHEAD" or "SETUP" or "GAMBLING_CHIP" or "TRANSCENDENCE" or
            "ALL_FOR_ONE" or "HELLO_WORLD" or "CREATIVE_AI" or "SYNTHESIS" or
            "COMPACT" or "CALCULATED_GAMBLE" or "PREPARED" or "ACROBATICS" or
            "BACKFLIP" or "EXPERTISE" or "REFLEX" or "TACTICIAN" or "OFFERING" or
            "BATTLE_TRANCE" or "DARK_EMBRACE" or "EVOLVE" or "POMMEL_STRIKE" or
            "SHRUG_IT_OFF" or "BURNING_PACT" or "HEADBUTT" or "TRUE_GRIT" or
            "MODDED" or "SPINNING_TOP" or "UNCEASING_TOP" or "SUBROUTINE")
            return true;

        // Check dynamic stats for any other STS2 card that draws cards
        ReadCardQuickStats(card, pcs.Energy, out _, out _, out _, out int drawAmt, out _);
        if (drawAmt > 0)
            return true;

        // Heatsinks draws whenever a Power is played
        if (card.Type == CardType.Power && HasPlayerPowerSubstr(player, "HEATSINK"))
            return true;

        // Random-target cards or evoking a Lightning orb against 2+ alive enemies
        if (card.TargetType == TargetType.RandomEnemy ||
            cid is "RIP_AND_TEAR" or "THUNDER_STRIKE" or "BOUNCING_FLASK" or "SWORD_BOOMERANG")
        {
            if (aliveCnt >= 2) isRandomTarget = true;
        }
        if (aliveCnt >= 2 && !HasPlayerPowerSubstr(player, "ELECTRODYNAMICS"))
        {
            var oq = pcs.OrbQueue;
            var orbs = oq?.Orbs;
            bool frontIsLightning = orbs != null && orbs.Count > 0 && orbs[0] != null &&
                orbs[0].GetType().Name.Contains("Lightning", StringComparison.OrdinalIgnoreCase);
            bool orbsFull = oq != null && oq.Capacity > 0 && orbs != null && orbs.Count >= oq.Capacity;
            bool evokesFront = cid is "DUALCAST" or "MULTI_CAST" or "RECURSION" or "FISSION" ||
                (orbsFull && (IsOrbChannelCard(cid) || IsFrostChannelCard(cid) || IsPlasmaChannelCard(cid)));
            if (frontIsLightning && evokesFront)
                isRandomTarget = true;
        }
        return false;
    }

    private static ulong ComputeBeamStateSignature(CombatState? cs, Player player, int potionsInSeq, bool includeHand = true)
    {
        ulong h = 14695981039346656037UL;
        static void Mix(ref ulong acc, ulong val)
        {
            acc ^= val;
            acc *= 1099511628211UL;
        }

        Mix(ref h, (ulong)(player.Creature?.CurrentHp ?? 0));
        Mix(ref h, (ulong)(player.Creature?.Block ?? 0));
        Mix(ref h, (ulong)(player.PlayerCombatState?.Energy ?? 0));
        Mix(ref h, (ulong)(player.PlayerCombatState?.Stars ?? 0));
        Mix(ref h, (ulong)potionsInSeq);

        // Hand multiset hash (only for deterministic mid-turn states; excluded post-EOT where Turn-2 hand is random!)
        if (includeHand)
        {
            var hand = player.PlayerCombatState?.Hand?.Cards;
            if (hand != null)
            {
                ulong handSum = 0;
                ulong handXor = 0;
                Mix(ref h, (ulong)hand.Count);
                for (int i = 0; i < hand.Count; i++)
                {
                    var c = hand[i];
                    if (c == null) continue;
                    ulong ch = (ulong)(uint)StringComparer.Ordinal.GetHashCode(c.Id.Entry);
                    ch = (ch * 31UL) ^ (ulong)(c.IsUpgraded ? 1 : 0);
                    ch = (ch * 31UL) ^ (ulong)(uint)(c.EnergyCost?.GetResolved() ?? 0);
                    handSum += ch;
                    handXor ^= (ch * 0x9E3779B97F4A7C15UL);
                }
                Mix(ref h, handSum);
                Mix(ref h, handXor);
            }
        }

        // Orb queue (order-sensitive!)
        var oq = player.PlayerCombatState?.OrbQueue;
        if (oq != null)
        {
            Mix(ref h, (ulong)oq.Capacity);
            var orbs = oq.Orbs;
            if (orbs != null)
            {
                Mix(ref h, (ulong)orbs.Count);
                for (int i = 0; i < orbs.Count; i++)
                {
                    var o = orbs[i];
                    if (o == null) continue;
                    Mix(ref h, (ulong)(uint)StringComparer.Ordinal.GetHashCode(o.GetType().Name));
                    Mix(ref h, (ulong)(int)o.EvokeVal);
                }
            }
        }

        // Player powers
        if (player.Creature?.Powers != null)
        {
            ulong pSum = 0;
            foreach (var pw in player.Creature.Powers)
            {
                if (pw == null || pw.Amount == 0) continue;
                ulong ph = ((ulong)(uint)StringComparer.Ordinal.GetHashCode(pw.Id.Entry) * 131UL) ^ (ulong)(uint)pw.Amount;
                pSum += ph;
            }
            Mix(ref h, pSum);
        }

        // Enemies HP, block, key debuffs
        if (cs?.Enemies != null)
        {
            for (int i = 0; i < cs.Enemies.Count; i++)
            {
                var e = cs.Enemies[i];
                if (e == null) continue;
                Mix(ref h, (ulong)(e.IsAlive ? e.CurrentHp : -1));
                Mix(ref h, (ulong)e.Block);
                if (e.Powers != null)
                {
                    ulong epSum = 0;
                    foreach (var pw in e.Powers)
                    {
                        if (pw == null || pw.Amount == 0) continue;
                        epSum += ((ulong)(uint)StringComparer.Ordinal.GetHashCode(pw.Id.Entry) * 131UL) ^ (ulong)(uint)pw.Amount;
                    }
                    Mix(ref h, epSum);
                }
            }
        }
        return h;
    }

    private static float ScoreTurn1BeamLeaf(
        CombatState? t1Cs,
        Player player,
        int act,
        int floor,
        int roomType,
        int bossId,
        int rootWeightedEhp,
        int rootMaxSteam,
        int rootMaxAsleep,
        float richAzW,
        float richHpW,
        float richRunW,
        float potionCost)
    {
        float bRichAzW = richAzW * 0.30f;
        float bRichHpW = richHpW * 0.30f;
        float bRichRunW = richRunW * 0.30f;
        float bRichMax = ComputeRichMaxBonus(bRichAzW, bRichHpW, bRichRunW);

        if (IsCombatVictory(player, t1Cs))
        {
            int hp = Math.Max(0, player.Creature?.CurrentHp ?? 0);
            return ScoreVictory(hp, 1, roomType, bRichMax) - potionCost;
        }
        if (IsPlayerDefeated(player))
        {
            int remEhp = SumWeightedEnemyHp(t1Cs);
            return ScoreDefeat(1, 4, roomType, bossId, t1Cs, remEhp, rootWeightedEhp, player) - potionCost;
        }
        float sc = ScoreOngoingHorizon(
            t1Cs, player, act, floor, roomType, bossId,
            bRichAzW, bRichHpW, bRichRunW) - potionCost;
        if (rootMaxSteam > 0 && t1Cs != null)
        {
            int t1Rem = SumWeightedEnemyHp(t1Cs);
            int dmgProg = Math.Max(0, rootWeightedEhp - t1Rem);
            float raceW = rootMaxSteam >= 32 ? 7.5f : (rootMaxSteam >= 20 ? 5.0f : 3.0f);
            sc += dmgProg * raceW;
        }
        if (rootMaxAsleep >= 2 && t1Cs != null)
        {
            int curAsleep = GetMaxAsleepBoss(t1Cs);
            if (curAsleep == 0)
                sc -= 380f * (rootMaxAsleep - 1);
        }
        return sc;
    }

    private static List<BeamFollowUp> GenerateBeamFollowUpActions(
        Player player,
        CombatState? cs,
        int maxBranch,
        bool turnAlreadyPlayedCard,
        string lastCommKey)
    {
        var outList = new List<BeamFollowUp>(maxBranch + 2);
        if (cs == null || !CombatManager.Instance.IsInProgress || player.Creature == null || player.Creature.IsDead)
            return outList;
        var pcs = player.PlayerCombatState;
        if (pcs == null) return outList;
        var hand = pcs.Hand?.Cards;
        if (hand == null || hand.Count == 0) return outList;

        var alive = GetAliveEnemies(cs);
        if (alive.Count == 0 && AllEnemiesDead(cs)) return outList;

        var playerCreatures = cs.PlayerCreatures?.ToList();
        var enemies = new EnemyMeta[alive.Count];
        int totalIncDmg = 0, totalIncHits = 0, totalTaintedOnSkill = 0, maxSteamEruption = 0, enemySandpit = 0;
        int maxEnrage = 0, crabAliveCount = 0, maxCrabHp = 0;
        bool witheringAtOne = false, allEnemiesIntangible = alive.Count > 0, anyEnrage = false, hasAsleepBoss = false, hasQueen = false;
        int totalEffEnemyHp = SumWeightedEnemyHp(cs);
        for (int ei = 0; ei < alive.Count; ei++)
        {
            int inc = GetEnemyIncomingDamageAndHits(alive[ei], playerCreatures, out int ihits);
            var em = new EnemyMeta(ei, alive[ei], inc, ihits);
            enemies[ei] = em;
            totalIncDmg += inc;
            totalIncHits += ihits;
            totalTaintedOnSkill += em.TaintedOnSkill;
            if (em.SteamEruption > maxSteamEruption) maxSteamEruption = em.SteamEruption;
            if (em.Sandpit > 0) enemySandpit = (enemySandpit == 0) ? em.Sandpit : Math.Min(enemySandpit, em.Sandpit);
            if (em.WitheringPresence == 1) witheringAtOne = true;
            if (!em.Intangible) allEnemiesIntangible = false;
            if (em.Enrage > 0) { anyEnrage = true; if (em.Enrage > maxEnrage) maxEnrage = em.Enrage; }
            if (em.Asleep > 0 && em.Hp > 40) hasAsleepBoss = true;
            if (em.CrabRage) { crabAliveCount++; if (em.Hp > maxCrabHp) maxCrabHp = em.Hp; }
            if (em.IsQueen) hasQueen = true;
        }

        int playerStr = 0, playerDex = 0, playerFocus = 0, playerBuffer = 0, playerSandpit = enemySandpit;
        int playerMetallicize = 0, playerPlating = 0, playerEchoForm = 0;
        bool playerWeak = false, playerVuln = false, playerFrail = false, playerArtifact = false, playerRetainsBlock = false;
        if (player.Creature.Powers != null)
        {
            foreach (var pw in player.Creature.Powers)
            {
                if (pw == null) continue;
                if (pw is FocusPower) playerFocus += pw.Amount;
                else if (pw is BufferPower) playerBuffer += pw.Amount;
                else if (pw is ArtifactPower) playerArtifact = pw.Amount > 0;
                else
                {
                    var pe = pw.Id.Entry.ToUpperInvariant();
                    if (pe == "STRENGTH_POWER") playerStr += pw.Amount;
                    else if (pe == "DEXTERITY_POWER") playerDex += pw.Amount;
                    else if (pe == "WEAK_POWER") playerWeak = pw.Amount > 0;
                    else if (pe == "VULNERABLE_POWER") playerVuln = pw.Amount > 0;
                    else if (pe == "FRAIL_POWER") playerFrail = pw.Amount > 0;
                    else if (pe == "METALLICIZE_POWER") playerMetallicize += pw.Amount;
                    else if (pe == "PLATING_POWER" || pe == "PLATED_ARMOR_POWER") playerPlating += pw.Amount;
                    else if (pe == "BLUR_POWER" || pe == "BARRICADE_POWER") playerRetainsBlock = true;
                    else if (pe.Contains("ECHO_FORM")) playerEchoForm += pw.Amount;
                    else if (pe.Contains("SANDPIT") && pw.Amount > 0)
                        playerSandpit = (playerSandpit == 0) ? pw.Amount : Math.Min(playerSandpit, pw.Amount);
                }
            }
        }

        var orbQueue = pcs.OrbQueue;
        int orbCount = orbQueue?.Orbs?.Count ?? 0;
        bool orbsFull = orbQueue != null && orbQueue.Capacity > 0 && orbCount >= orbQueue.Capacity;
        int passiveFrostBlock = 0, frontOrbKind = 0, frontOrbEvoke = 0;
        if (orbQueue?.Orbs != null && orbCount > 0)
        {
            for (int oi = 0; oi < orbCount; oi++)
            {
                var orb = orbQueue.Orbs[oi];
                if (orb == null) continue;
                var oname = orb.GetType().Name;
                int kind = oname.Contains("Lightning", StringComparison.OrdinalIgnoreCase) ? 1 :
                           oname.Contains("Frost", StringComparison.OrdinalIgnoreCase) ? 2 :
                           oname.Contains("Dark", StringComparison.OrdinalIgnoreCase) ? 3 :
                           oname.Contains("Plasma", StringComparison.OrdinalIgnoreCase) ? 4 :
                           oname.Contains("Glass", StringComparison.OrdinalIgnoreCase) ? 5 : 0;
                if (oi == 0) { frontOrbKind = kind; frontOrbEvoke = (int)orb.EvokeVal; }
                if (kind == 2) passiveFrostBlock += Math.Max(0, (int)orb.PassiveVal);
            }
        }
        bool frontIsChargedDark = frontOrbKind == 3 && frontOrbEvoke >= 16;
        int playerHp = player.Creature.CurrentHp;
        int playerBlock = player.Creature.Block;
        int projectedBlock = playerBlock + passiveFrostBlock + playerMetallicize + playerPlating;
        int unblockedInc = Math.Max(0, totalIncDmg - projectedBlock);
        bool facingLethal = unblockedInc >= playerHp && playerBuffer <= 0;

        int handStatusCount = 0, totalPlayableCost = 0;
        bool biasedInHand = false, playablePowerInHand = false, hasAutoShields = false;
        for (int hi = 0; hi < hand.Count; hi++)
        {
            var hc = hand[hi];
            if (hc == null) continue;
            if (hc.Type == CardType.Status) handStatusCount++;
            var hcid = hc.Id.Entry.ToUpperInvariant();
            if (hcid == "BIASED_COGNITION") biasedInHand = true;
            if (hcid == "AUTO_SHIELDS") hasAutoShields = true;
            if (hc.Type == CardType.Power && hcid != "SIGNAL_BOOST" && hc.CanPlay(out _, out _))
                playablePowerInHand = true;
            if (hc.Type != CardType.Status && hc.Type != CardType.Curse)
            {
                int hcCost = hc.EnergyCost?.CostsX == true ? pcs.Energy : Math.Max(0, hc.EnergyCost?.GetResolved() ?? 0);
                totalPlayableCost += hcCost;
            }
        }
        bool energyUseful = totalPlayableCost > pcs.Energy;
        bool echoReady = playerEchoForm > 0 && !turnAlreadyPlayedCard;
        bool allowCommPruning = !echoReady && !hasAutoShields && !witheringAtOne;

        var seen = new HashSet<(string id, int cost, bool upg, bool isBound)>();
        var all = new List<BeamFollowUp>(12);

        for (int hi = 0; hi < hand.Count; hi++)
        {
            var card = hand[hi];
            if (card == null) continue;
            string cidUpper = card.Id.Entry.ToUpperInvariant();
            if (IsEngineStallCard(cidUpper)) continue;
            if (card.CurrentStarCost > 0 && pcs.Stars < card.CurrentStarCost) continue;
            if (!card.CanPlay(out _, out _)) continue;

            int resolvedCost = card.EnergyCost?.CostsX == true ? pcs.Energy : Math.Max(0, card.EnergyCost?.GetResolved() ?? 0);
            bool isBound = card.Affliction != null;
            if (!seen.Add((cidUpper, resolvedCost, card.IsUpgraded, isBound))) continue;

            bool hasUnboundDup = false;
            if (isBound)
            {
                for (int uj = 0; uj < hand.Count; uj++)
                {
                    if (uj == hi) continue;
                    var uc = hand[uj];
                    if (uc != null && uc.Affliction == null && uc.Id.Entry == card.Id.Entry &&
                        uc.IsUpgraded == card.IsUpgraded && uc.CanPlay(out _, out _))
                    {
                        hasUnboundDup = true;
                        break;
                    }
                }
            }

            ReadCardQuickStats(card, pcs.Energy, out int baseDmg, out int hits, out int baseBlock, out int drawAmt, out int energyAmt);
            if (cidUpper == "BARRAGE") hits = orbCount;
            int estBlock = baseBlock > 0
                ? Math.Max(0, (int)MathF.Floor((baseBlock + playerDex) * (playerFrail ? 0.75f : 1f)))
                : 0;

            bool isComm = allowCommPruning && IsStrictlyCommutativeCard(cidUpper);

            if (card.TargetType == TargetType.AnyEnemy)
            {
                if (enemies.Length == 0) continue;
                int primaryTgt = PickRolloutTarget(
                    enemies, hasQueen, crabAliveCount, maxCrabHp,
                    baseDmg, hits, playerStr, playerWeak, IsDebuffCard(cidUpper));
                if (primaryTgt < 0) continue;

                // Pick up to 2 distinct smart targets when multiple enemies exist
                int secondTgt = -1;
                if (enemies.Length >= 2)
                {
                    int bestAltScore = int.MinValue;
                    for (int ei = 0; ei < enemies.Length; ei++)
                    {
                        if (ei == primaryTgt) continue;
                        var em = enemies[ei];
                        if (em.Hp >= 999999) continue;
                        int altSc = em.IncDmg * 4 - em.EffHp;
                        if (em.Minion || em.IsAmalgam) altSc -= 80;
                        if (altSc > bestAltScore) { bestAltScore = altSc; secondTgt = ei; }
                    }
                }

                for (int tiPass = 0; tiPass < 2; tiPass++)
                {
                    int tidx = tiPass == 0 ? primaryTgt : secondTgt;
                    if (tidx < 0) continue;
                    string ckey = isComm ? $"{cidUpper}:{tidx}:{(card.IsUpgraded ? 1 : 0)}:{resolvedCost}" : "";
                    if (isComm && !string.IsNullOrEmpty(lastCommKey) && string.CompareOrdinal(ckey, lastCommKey) < 0)
                        continue;

                    float tacScore = ScoreRolloutCard(
                        card, resolvedCost, pcs.Energy, baseDmg, hits, estBlock, drawAmt, energyAmt,
                        tidx, enemies, totalEffEnemyHp, allEnemiesIntangible, anyEnrage, maxEnrage, hasAsleepBoss,
                        totalTaintedOnSkill, totalIncHits, maxSteamEruption,
                        crabAliveCount, maxCrabHp, playerHp, unblockedInc, facingLethal,
                        playerFocus, playerBuffer, playerStr, playerWeak, playerVuln, playerArtifact, playerRetainsBlock,
                        playerSandpit, orbCount, orbsFull, frontOrbKind, frontOrbEvoke, frontIsChargedDark,
                        handStatusCount, energyUseful, biasedInHand, playablePowerInHand, hasUnboundDup, echoReady,
                        witheringAtOne, out bool witherGuarded);
                    if (witherGuarded && tacScore <= -400f) continue;

                    all.Add(new BeamFollowUp
                    {
                        Action = new ReplayAction
                        {
                            Action = "play_card",
                            Args = new Dictionary<string, object?> { ["card_index"] = hi, ["target_index"] = tidx },
                        },
                        Priority = tacScore - (tiPass == 1 ? 35f : 0f),
                        IsCommutative = isComm,
                        CommKey = ckey,
                    });
                }
            }
            else
            {
                string ckey = isComm ? $"{cidUpper}:-1:{(card.IsUpgraded ? 1 : 0)}:{resolvedCost}" : "";
                if (isComm && !string.IsNullOrEmpty(lastCommKey) && string.CompareOrdinal(ckey, lastCommKey) < 0)
                    continue;

                float tacScore = ScoreRolloutCard(
                    card, resolvedCost, pcs.Energy, baseDmg, hits, estBlock, drawAmt, energyAmt,
                    -1, enemies, totalEffEnemyHp, allEnemiesIntangible, anyEnrage, maxEnrage, hasAsleepBoss,
                    totalTaintedOnSkill, totalIncHits, maxSteamEruption,
                    crabAliveCount, maxCrabHp, playerHp, unblockedInc, facingLethal,
                    playerFocus, playerBuffer, playerStr, playerWeak, playerVuln, playerArtifact, playerRetainsBlock,
                    playerSandpit, orbCount, orbsFull, frontOrbKind, frontOrbEvoke, frontIsChargedDark,
                    handStatusCount, energyUseful, biasedInHand, playablePowerInHand, hasUnboundDup, echoReady,
                    witheringAtOne, out bool witherGuarded);
                if (witherGuarded && tacScore <= -400f) continue;

                all.Add(new BeamFollowUp
                {
                    Action = new ReplayAction
                    {
                        Action = "play_card",
                        Args = new Dictionary<string, object?> { ["card_index"] = hi },
                    },
                    Priority = tacScore,
                    IsCommutative = isComm,
                    CommKey = ckey,
                });
            }
        }

        if (all.Count > maxBranch)
        {
            all.Sort((a, b) => b.Priority.CompareTo(a.Priority));
            for (int i = 0; i < maxBranch; i++)
                outList.Add(all[i]);
        }
        else
        {
            all.Sort((a, b) => b.Priority.CompareTo(a.Priority));
            outList.AddRange(all);
        }
        return outList;
    }

    /// <summary>
    /// Stage-1 In-Engine Complete-Turn Beam Search (strict fair play: ALWAYS calls
    /// ReshuffleAndReseedMidCombat(beamSeed) before any action and stops deterministic expansion at
    /// any draw / selection / random-card action!).
    /// </summary>
    public Dictionary<string, object?> EvalCombatTurnBeam(
        List<ReplayAction> history,
        List<ReplayAction> rootCandidates,
        ulong beamSeed,
        int beamWidth,
        int maxDepth,
        int maxNodeEvals,
        int maxReturnLines,
        int act,
        int floor,
        int roomType,
        int bossId,
        float richAzW,
        float richHpW,
        float richRunW,
        float azPolW,
        int potionsUsedThisCombat = 0)
    {
        if (_cachedCheckpoint == null)
            return Error("No cached combat checkpoint; call cache_combat_checkpoint first");

        EnsureNeuralModelsLoaded();

        bool prevFastMode = _fastMode;
        bool prevSuppressLogs = _suppressLogs;
        _fastMode = true;
        _suppressLogs = true;
        SetEngineLogLevel(true);

        try
        {
            int effBeamW = Math.Clamp(beamWidth, 1, 16);
            int effMaxDepth = Math.Clamp(maxDepth, 1, 10);
            int effMaxEvals = Math.Clamp(maxNodeEvals, 4, 160);
            int effMaxReturn = Math.Clamp(maxReturnLines, 1, 16);
            int maxBranch = roomType >= 2 ? 5 : 4;
            long rpcDeadline = Environment.TickCount64 + 18_000;

            var completedLines = new List<BeamNode>(32);
            var frontier = new List<BeamNode>(effBeamW * 2);
            var seenMidState = new Dictionary<ulong, int>(64); // sig -> minPotionsUsed
            BeamNode? bestLethal = null;
            int nodeEvals = 0;
            int rootPlayerHp = 0;

            static bool IsBetterLethal(BeamNode cand, BeamNode? cur)
            {
                if (cur == null) return true;
                if (cand.PotionsUsed != cur.PotionsUsed) return cand.PotionsUsed < cur.PotionsUsed;
                if (cand.LethalHp != cur.LethalHp) return cand.LethalHp > cur.LethalHp;
                return cand.Actions.Count < cur.Actions.Count;
            }

            // Helper: evaluate a single candidate prefix `[...parentActions, nextAct]` in ONE restore!
            void EvaluatePrefix(
                List<ReplayAction>? parentActions,
                List<BeamStepSnapshot>? parentSnaps,
                int parentPotions,
                float parentPotCost,
                bool parentHadRandomTarget,
                bool parentPlayedCard,
                ReplayAction nextAct,
                bool nextIsComm,
                string nextCommKey,
                int depth,
                List<BeamNode> nextFrontier)
            {
                if (nodeEvals >= effMaxEvals || Environment.TickCount64 >= rpcDeadline)
                    return;
                nodeEvals++;

                try
                {
                    if (!RestoreCachedCombat(history))
                        return;

                    var player = _runState!.Players[0];
                    var preCs = CombatManager.Instance.DebugOnlyGetState();
                    if (preCs == null || player.Creature == null || player.Creature.IsDead)
                        return;

                    if (HasPendingSelection)
                    {
                        AutoResolvePendingSelections(player, preCs);
                        preCs = CombatManager.Instance.DebugOnlyGetState();
                        if (preCs == null || player.Creature == null || player.Creature.IsDead)
                            return;
                    }

                    if (rootPlayerHp <= 0)
                        rootPlayerHp = Math.Max(1, player.Creature.CurrentHp);

                    int rootWeightedEhp = SumWeightedEnemyHp(preCs);
                    int rootMaxSteam = GetMaxSteamEruption(preCs, out _);
                    int rootMaxAsleep = GetMaxAsleepBoss(preCs);

                    // STRICT FAIR PLAY: ALWAYS scramble draw pile + combat RNG BEFORE executing ANY action!
                    ReshuffleAndReseedMidCombat(beamSeed);

                    // Replay deterministic parent prefix
                    if (parentActions != null)
                    {
                        for (int pi = 0; pi < parentActions.Count; pi++)
                        {
                            if (!ExecuteCandidateAction(player, parentActions[pi]))
                                return;
                            if (HasPendingSelection || !CombatManager.Instance.IsInProgress || IsPlayerDefeated(player))
                                return;
                        }
                    }

                    var curCs = CombatManager.Instance.DebugOnlyGetState();
                    if (curCs == null || player.Creature == null || player.Creature.IsDead)
                        return;

                    // Capture exact pre-state snapshot for Python action queue validation
                    var stepSnap = CaptureBeamStepSnapshot(curCs, player);

                    int curPotions = parentPotions;
                    float curPotCost = parentPotCost;
                    if (nextAct.Action == "use_potion")
                    {
                        curPotCost += ComputePotionConservationCost(
                            curCs, player, nextAct.GetIntArg("potion_index", -1),
                            act, roomType, potionsUsedThisCombat + curPotions);
                        curPotions++;
                    }

                    var actions = parentActions != null
                        ? new List<ReplayAction>(parentActions.Count + 1)
                        : new List<ReplayAction>(1);
                    if (parentActions != null) actions.AddRange(parentActions);
                    actions.Add(nextAct);

                    var snaps = parentSnaps != null
                        ? new List<BeamStepSnapshot>(parentSnaps.Count + 1)
                        : new List<BeamStepSnapshot>(1);
                    if (parentSnaps != null) snaps.AddRange(parentSnaps);
                    snaps.Add(stepSnap);

                    if (nextAct.Action == "end_turn")
                    {
                        bool eotRandLight = HasRandomLightningAgainstMulti(curCs, player);
                        bool ended = FastEndTurn(player);
                        if (HasPendingSelection)
                            AutoResolvePendingSelections(player, CombatManager.Instance.DebugOnlyGetState());
                        var t1Cs = CombatManager.Instance.DebugOnlyGetState();
                        float sc = ScoreTurn1BeamLeaf(
                            t1Cs, player, act, floor, roomType, bossId,
                            rootWeightedEhp, rootMaxSteam, rootMaxAsleep,
                            richAzW, richHpW, richRunW, curPotCost);
                        if (!float.IsFinite(sc)) return;

                        var node = new BeamNode
                        {
                            Actions = actions,
                            StepStates = snaps,
                            IsCompleteTurn = true,
                            HadRandomTarget = parentHadRandomTarget || eotRandLight,
                            EotScore = sc,
                            EotSig = ComputeBeamStateSignature(t1Cs, player, curPotions, includeHand: false),
                            PotionsUsed = curPotions,
                            PotionCostAccum = curPotCost,
                        };
                        if (IsCombatVictory(player, t1Cs) && !node.HadRandomTarget)
                        {
                            node.LethalHp = Math.Max(0, player.Creature?.CurrentHp ?? 0);
                            if (IsBetterLethal(node, bestLethal))
                                bestLethal = node;
                        }
                        if (ended || IsCombatVictory(player, t1Cs) || IsPlayerDefeated(player))
                            completedLines.Add(node);
                        return;
                    }

                    bool isBranching = IsBranchingOrRandomAction(player, curCs, nextAct, out bool stepRandTarget);
                    bool hadRand = parentHadRandomTarget || stepRandTarget;
                    int drawCountBefore = player.PlayerCombatState?.DrawPile?.Cards?.Count ?? 0;

                    if (!ExecuteCandidateAction(player, nextAct))
                        return;

                    var postCs = CombatManager.Instance.DebugOnlyGetState();
                    int drawCountAfter = player.PlayerCombatState?.DrawPile?.Cards?.Count ?? 0;
                    bool drawChanged = drawCountAfter != drawCountBefore;
                    bool openedSel = HasPendingSelection;

                    // Immediate mid-turn victory!
                    if (!openedSel && IsCombatVictory(player, postCs))
                    {
                        int hp = Math.Max(0, player.Creature?.CurrentHp ?? 0);
                        float bRichMax = ComputeRichMaxBonus(richAzW * 0.30f, richHpW * 0.30f, richRunW * 0.30f);
                        float sc = ScoreVictory(hp, 0, roomType, bRichMax) + 5f - curPotCost;
                        var node = new BeamNode
                        {
                            Actions = actions,
                            StepStates = snaps,
                            IsCompleteTurn = true,
                            HadRandomTarget = hadRand || isBranching,
                            EotScore = sc,
                            EotSig = ComputeBeamStateSignature(postCs, player, curPotions),
                            PotionsUsed = curPotions,
                            PotionCostAccum = curPotCost,
                            LethalHp = hp,
                        };
                        if (!hadRand && !isBranching && !drawChanged)
                        {
                            if (IsBetterLethal(node, bestLethal))
                                bestLethal = node;
                        }
                        completedLines.Add(node);
                        return;
                    }

                    if (IsPlayerDefeated(player))
                        return;

                    bool playedCard = parentPlayedCard || nextAct.Action == "play_card";

                    // Branching / draw / card-select / unexpected draw -> treat as prefix terminal (never expand!)
                    if (isBranching || openedSel || drawChanged || !IsPlayPhase())
                    {
                        if (HasPendingSelection)
                            AutoResolvePendingSelections(player, CombatManager.Instance.DebugOnlyGetState());
                        if (!IsCombatVictory(player, CombatManager.Instance.DebugOnlyGetState()) && !IsPlayerDefeated(player))
                        {
                            RolloutPlayTurn(player, act, floor, roomType, bossId, azPolW, turnAlreadyPlayedCard: playedCard);
                            if (HasPendingSelection)
                                AutoResolvePendingSelections(player, CombatManager.Instance.DebugOnlyGetState());
                            if (!IsCombatVictory(player, CombatManager.Instance.DebugOnlyGetState()) && !IsPlayerDefeated(player))
                            {
                                FastEndTurn(player);
                                if (HasPendingSelection)
                                    AutoResolvePendingSelections(player, CombatManager.Instance.DebugOnlyGetState());
                            }
                        }
                        var t1Cs = CombatManager.Instance.DebugOnlyGetState();
                        float sc = ScoreTurn1BeamLeaf(
                            t1Cs, player, act, floor, roomType, bossId,
                            rootWeightedEhp, rootMaxSteam, rootMaxAsleep,
                            richAzW, richHpW, richRunW, curPotCost);
                        if (!float.IsFinite(sc)) return;

                        completedLines.Add(new BeamNode
                        {
                            Actions = actions,
                            StepStates = snaps,
                            IsCompleteTurn = false,
                            HadRandomTarget = true, // branching prefix: never queue past it
                            EotScore = sc,
                            EotSig = ComputeBeamStateSignature(t1Cs, player, curPotions, includeHand: false) ^ ((ulong)actions.Count * 0x517CC1B727220A95UL),
                            PotionsUsed = curPotions,
                            PotionCostAccum = curPotCost,
                        });
                        return;
                    }

                    // Deterministic mid-turn state!
                    // 1. Transposition check BEFORE spending work expanding duplicates
                    ulong midSig = ComputeBeamStateSignature(postCs, player, curPotions);
                    bool alreadyExpanded = seenMidState.TryGetValue(midSig, out int prevPots) && prevPots <= curPotions;
                    if (!alreadyExpanded)
                        seenMidState[midSig] = curPotions;

                    // 2. Capture follow-up actions + EOT pre-state BEFORE ending turn (in the SAME restore!)
                    string nextLastComm = nextIsComm ? nextCommKey : "";
                    List<BeamFollowUp> followUps = (!alreadyExpanded && depth < effMaxDepth)
                        ? GenerateBeamFollowUpActions(player, postCs, maxBranch, playedCard, nextLastComm)
                        : new List<BeamFollowUp>(0);
                    var eotStepSnap = CaptureBeamStepSnapshot(postCs, player);
                    bool eotRandLight2 = HasRandomLightningAgainstMulti(postCs, player);

                    if (followUps.Count == 0)
                    {
                        // Truly complete turn (no playable follow-ups left) OR hit maxDepth/duplicate!
                        // Check whether any playable card still exists (if hit maxDepth with playable cards left, finish with RolloutPlayTurn!)
                        bool stillHasPlayable = false;
                        var postHand = player.PlayerCombatState?.Hand?.Cards;
                        var postPcs = player.PlayerCombatState;
                        if (postHand != null && postPcs != null)
                        {
                            for (int hi = 0; hi < postHand.Count; hi++)
                            {
                                var hc = postHand[hi];
                                if (hc == null || IsEngineStallCard(hc.Id.Entry.ToUpperInvariant())) continue;
                                if (hc.CurrentStarCost > 0 && postPcs.Stars < hc.CurrentStarCost) continue;
                                if (hc.CanPlay(out _, out _)) { stillHasPlayable = true; break; }
                            }
                        }

                        if (!stillHasPlayable)
                        {
                            // Genuine complete Turn-1 sequence!
                            FastEndTurn(player);
                            if (HasPendingSelection)
                                AutoResolvePendingSelections(player, CombatManager.Instance.DebugOnlyGetState());

                            var endCs = CombatManager.Instance.DebugOnlyGetState();
                            float eotScore = ScoreTurn1BeamLeaf(
                                endCs, player, act, floor, roomType, bossId,
                                rootWeightedEhp, rootMaxSteam, rootMaxAsleep,
                                richAzW, richHpW, richRunW, curPotCost);
                            if (!float.IsFinite(eotScore)) return;

                            ulong eotSig = ComputeBeamStateSignature(endCs, player, curPotions, includeHand: false);
                            var completeActions = new List<ReplayAction>(actions.Count + 1);
                            completeActions.AddRange(actions);
                            completeActions.Add(new ReplayAction { Action = "end_turn", Args = new Dictionary<string, object?>() });
                            var completeSnaps = new List<BeamStepSnapshot>(snaps.Count + 1);
                            completeSnaps.AddRange(snaps);
                            completeSnaps.Add(eotStepSnap);

                            var completeNode = new BeamNode
                            {
                                Actions = completeActions,
                                StepStates = completeSnaps,
                                IsCompleteTurn = true,
                                HadRandomTarget = hadRand || eotRandLight2,
                                EotScore = eotScore,
                                EotSig = eotSig,
                                MidSig = midSig,
                                PotionsUsed = curPotions,
                                PotionCostAccum = curPotCost,
                            };
                            if (IsCombatVictory(player, endCs) && !completeNode.HadRandomTarget)
                            {
                                completeNode.LethalHp = Math.Max(0, player.Creature?.CurrentHp ?? 0);
                                if (IsBetterLethal(completeNode, bestLethal))
                                    bestLethal = completeNode;
                            }
                            completedLines.Add(completeNode);
                        }
                        else if (!alreadyExpanded)
                        {
                            // Reached maxDepth with playable cards still in hand: score via RolloutPlayTurn and keep as prefix (IsCompleteTurn = false)!
                            RolloutPlayTurn(player, act, floor, roomType, bossId, azPolW, turnAlreadyPlayedCard: playedCard);
                            if (HasPendingSelection)
                                AutoResolvePendingSelections(player, CombatManager.Instance.DebugOnlyGetState());
                            if (!IsCombatVictory(player, CombatManager.Instance.DebugOnlyGetState()) && !IsPlayerDefeated(player))
                            {
                                FastEndTurn(player);
                                if (HasPendingSelection)
                                    AutoResolvePendingSelections(player, CombatManager.Instance.DebugOnlyGetState());
                            }
                            var endCs = CombatManager.Instance.DebugOnlyGetState();
                            float eotScore = ScoreTurn1BeamLeaf(
                                endCs, player, act, floor, roomType, bossId,
                                rootWeightedEhp, rootMaxSteam, rootMaxAsleep,
                                richAzW, richHpW, richRunW, curPotCost);
                            if (!float.IsFinite(eotScore)) return;

                            completedLines.Add(new BeamNode
                            {
                                Actions = actions,
                                StepStates = snaps,
                                IsCompleteTurn = false,
                                HadRandomTarget = hadRand,
                                EotScore = eotScore,
                                EotSig = ComputeBeamStateSignature(endCs, player, curPotions, includeHand: false),
                                MidSig = midSig,
                                PotionsUsed = curPotions,
                                PotionCostAccum = curPotCost,
                            });
                        }
                        return;
                    }

                    // Playable follow-ups exist AND we are not at maxDepth!
                    // Check if any early-stop mechanic exists (Wither=1, Enrage, Asleep, Thorns, VitalSpark)
                    bool hasEarlyStop = false;
                    if (postCs?.Enemies != null)
                    {
                        foreach (var e in postCs.Enemies)
                        {
                            if (e == null || !e.IsAlive || e.CurrentHp <= 0 || e.Powers == null) continue;
                            foreach (var pw in e.Powers)
                            {
                                if (pw == null || pw.Amount <= 0) continue;
                                var pe = pw.Id.Entry.ToUpperInvariant();
                                if ((pe.Contains("WITHERING_PRESENCE") && pw.Amount == 1) ||
                                    pe.Contains("ENRAGE") || pe.Contains("ASLEEP") || pe.Contains("SLUMBER") ||
                                    pe.Contains("THORNS") || pe.Contains("SHARP_HIDE") ||
                                    pe.Contains("VITAL_SPARK") || pe.Contains("TAINTED_ON_SKILL"))
                                {
                                    hasEarlyStop = true;
                                    break;
                                }
                            }
                            if (hasEarlyStop) break;
                        }
                    }

                    // Score this frontier node accurately by completing the remainder of Turn 1 with RolloutPlayTurn + FastEndTurn!
                    // (Never starve 0-cost/energy/scaling openers like TURBO/Zap/Defragment by ending turn with 2+ unspent energy!)
                    RolloutPlayTurn(player, act, floor, roomType, bossId, azPolW, turnAlreadyPlayedCard: playedCard);
                    if (HasPendingSelection)
                        AutoResolvePendingSelections(player, CombatManager.Instance.DebugOnlyGetState());
                    bool rolloutMidKill = IsCombatVictory(player, CombatManager.Instance.DebugOnlyGetState());
                    if (!rolloutMidKill && !IsPlayerDefeated(player))
                    {
                        FastEndTurn(player);
                        if (HasPendingSelection)
                            AutoResolvePendingSelections(player, CombatManager.Instance.DebugOnlyGetState());
                    }
                    var rollEndCs = CombatManager.Instance.DebugOnlyGetState();
                    float frontierScore = ScoreTurn1BeamLeaf(
                        rollEndCs, player, act, floor, roomType, bossId,
                        rootWeightedEhp, rootMaxSteam, rootMaxAsleep,
                        richAzW, richHpW, richRunW, curPotCost);
                    if (!float.IsFinite(frontierScore)) return;

                    ulong rollEotSig = ComputeBeamStateSignature(rollEndCs, player, curPotions, includeHand: false);
                    var frontierNode = new BeamNode
                    {
                        Actions = actions,
                        StepStates = snaps,
                        NextActions = followUps,
                        IsCompleteTurn = false,
                        HadRandomTarget = hadRand,
                        EotScore = frontierScore,
                        EotSig = rollEotSig,
                        MidSig = midSig,
                        PotionsUsed = curPotions,
                        PotionCostAccum = curPotCost,
                        LastCommKey = nextLastComm,
                    };
                    nextFrontier.Add(frontierNode);

                    // Also allow stopping early right here when an early-stop enemy mechanic is active!
                    if (hasEarlyStop)
                    {
                        var stopActions = new List<ReplayAction>(actions.Count + 1);
                        stopActions.AddRange(actions);
                        stopActions.Add(new ReplayAction { Action = "end_turn", Args = new Dictionary<string, object?>() });
                        var stopSnaps = new List<BeamStepSnapshot>(snaps.Count + 1);
                        stopSnaps.AddRange(snaps);
                        stopSnaps.Add(eotStepSnap);
                        completedLines.Add(new BeamNode
                        {
                            Actions = stopActions,
                            StepStates = stopSnaps,
                            IsCompleteTurn = true,
                            HadRandomTarget = hadRand || eotRandLight2,
                            EotScore = frontierScore - 15f,
                            EotSig = rollEotSig ^ 0xA5A5A5A5UL,
                            MidSig = midSig,
                            PotionsUsed = curPotions,
                            PotionCostAccum = curPotCost,
                        });
                    }
                }
                catch
                {
                    // Ignore single malformed branch safely
                }
            }

            // Depth 1: expand assigned root candidates
            for (int r = 0; r < rootCandidates.Count; r++)
            {
                if (bestLethal != null && bestLethal.PotionsUsed == 0 && bestLethal.LethalHp >= rootPlayerHp)
                    break;
                var rc = rootCandidates[r];
                EvaluatePrefix(
                    parentActions: null,
                    parentSnaps: null,
                    parentPotions: 0,
                    parentPotCost: 0f,
                    parentHadRandomTarget: false,
                    parentPlayedCard: false,
                    nextAct: rc,
                    nextIsComm: false,
                    nextCommKey: "",
                    depth: 1,
                    nextFrontier: frontier);
            }

            // Depths 2..effMaxDepth
            for (int depth = 2; depth <= effMaxDepth && frontier.Count > 0; depth++)
            {
                if (nodeEvals >= effMaxEvals || Environment.TickCount64 >= rpcDeadline)
                    break;
                if (bestLethal != null && bestLethal.PotionsUsed == 0 && bestLethal.LethalHp >= rootPlayerHp)
                    break;

                frontier.Sort((a, b) => b.EotScore.CompareTo(a.EotScore));
                int keep = Math.Min(effBeamW, frontier.Count);
                var nextFrontier = new List<BeamNode>(effBeamW * 2);

                for (int fi = 0; fi < keep; fi++)
                {
                    var parent = frontier[fi];
                    bool parentPlayedCard = false;
                    for (int ai = 0; ai < parent.Actions.Count; ai++)
                        if (parent.Actions[ai].Action == "play_card") { parentPlayedCard = true; break; }

                    for (int ni = 0; ni < parent.NextActions.Count; ni++)
                    {
                        if (nodeEvals >= effMaxEvals || Environment.TickCount64 >= rpcDeadline)
                            break;
                        if (bestLethal != null && bestLethal.PotionsUsed == 0 && bestLethal.LethalHp >= rootPlayerHp)
                            break;
                        var fu = parent.NextActions[ni];
                        EvaluatePrefix(
                            parent.Actions,
                            parent.StepStates,
                            parent.PotionsUsed,
                            parent.PotionCostAccum,
                            parent.HadRandomTarget,
                            parentPlayedCard,
                            fu.Action,
                            fu.IsCommutative,
                            fu.CommKey,
                            depth,
                            nextFrontier);
                    }
                    // If we ran out of eval budget before expanding all children of `parent`,
                    // preserve `parent` as an unfinished prefix (`IsCompleteTurn = false`, NEVER appending fake `end_turn`!)
                    if (nodeEvals >= effMaxEvals || Environment.TickCount64 >= rpcDeadline)
                        completedLines.Add(parent);
                }
                // Preserve pruned frontier nodes as unfinished prefixes (`IsCompleteTurn = false`) if needed
                for (int fi = keep; fi < frontier.Count; fi++)
                    completedLines.Add(frontier[fi]);
                frontier = nextFrontier;
            }
            // Any remaining unexpanded frontier nodes at loop exit become valid `IsCompleteTurn = false` prefixes!
            for (int fi = 0; fi < frontier.Count; fi++)
                completedLines.Add(frontier[fi]);

            // Deduplicate completedLines by EotSig (keeping best EotScore / fewest potions)
            var bestBySig = new Dictionary<ulong, BeamNode>(completedLines.Count);
            for (int i = 0; i < completedLines.Count; i++)
            {
                var line = completedLines[i];
                if (!bestBySig.TryGetValue(line.EotSig, out var existing))
                {
                    bestBySig[line.EotSig] = line;
                }
                else
                {
                    bool better = line.EotScore > existing.EotScore + 1e-3f;
                    if (!better && MathF.Abs(line.EotScore - existing.EotScore) <= 1e-3f)
                    {
                        if (line.PotionsUsed != existing.PotionsUsed)
                            better = line.PotionsUsed < existing.PotionsUsed;
                        else if (line.IsCompleteTurn != existing.IsCompleteTurn)
                            better = line.IsCompleteTurn;
                        else
                            better = line.Actions.Count > existing.Actions.Count;
                    }
                    if (better)
                        bestBySig[line.EotSig] = line;
                }
            }
            var deduped = bestBySig.Values.ToList();
            deduped.Sort((a, b) => b.EotScore.CompareTo(a.EotScore));

            // Keep top effMaxReturn lines (ensuring at least 1 no-potion line and 1 potion line if present)
            var selected = new List<BeamNode>(effMaxReturn);
            for (int i = 0; i < deduped.Count && selected.Count < effMaxReturn; i++)
                selected.Add(deduped[i]);

            bool hasNoPot = selected.Any(x => x.PotionsUsed == 0);
            if (!hasNoPot)
            {
                var bestNoPot = deduped.FirstOrDefault(x => x.PotionsUsed == 0);
                if (bestNoPot != null)
                {
                    if (selected.Count >= effMaxReturn) selected[selected.Count - 1] = bestNoPot;
                    else selected.Add(bestNoPot);
                }
            }
            bool hasPot = selected.Any(x => x.PotionsUsed > 0);
            if (!hasPot)
            {
                var bestPot = deduped.FirstOrDefault(x => x.PotionsUsed > 0);
                if (bestPot != null && selected.Count < effMaxReturn + 1)
                    selected.Add(bestPot);
            }

            static Dictionary<string, object?> SerializeBeamNode(BeamNode n) => new()
            {
                ["actions"] = n.Actions.Select(SerializeReplayAction).ToList(),
                ["step_states"] = n.StepStates.Select(s => s.ToDict()).ToList(),
                ["is_complete_turn"] = n.IsCompleteTurn,
                ["had_random_target"] = n.HadRandomTarget,
                ["eot_score"] = n.EotScore,
                ["eot_sig"] = n.EotSig.ToString("X16"),
                ["potions_used"] = n.PotionsUsed,
                ["lethal_hp"] = n.LethalHp,
            };

            return new Dictionary<string, object?>
            {
                ["type"] = "eval_combat_turn_beam_result",
                ["lethal"] = bestLethal != null ? SerializeBeamNode(bestLethal) : null,
                ["lines"] = selected.Select(SerializeBeamNode).ToList(),
                ["node_evals"] = nodeEvals,
            };
        }
        finally
        {
            _fastMode = prevFastMode;
            _suppressLogs = prevSuppressLogs;
            SetEngineLogLevel(prevFastMode);
        }
    }

    /// <summary>
    /// Stage-2 Parallel CRN Multi-Turn Rollout Evaluator for complete Turn-1 action sequences
    /// (and branching Turn-1 prefixes that finish Turn 1 via RolloutPlayTurn inside each CRN seed!).
    /// </summary>
    public Dictionary<string, object?> EvalCombatSequences(
        List<ReplayAction> history,
        List<ReplaySequence> sequences,
        List<ulong> crnSeeds,
        int horizon,
        int act,
        int floor,
        int roomType,
        int bossId,
        float richAzW,
        float richHpW,
        float richRunW,
        float azPolW,
        int potionsUsedThisCombat = 0)
    {
        if (_cachedCheckpoint == null)
            return Error("No cached combat checkpoint; call cache_combat_checkpoint first");

        EnsureNeuralModelsLoaded();

        bool prevFastMode = _fastMode;
        bool prevSuppressLogs = _suppressLogs;
        _fastMode = true;
        _suppressLogs = true;
        SetEngineLogLevel(true);

        try
        {
            int effHorizon = Math.Max(0, horizon);
            float richMaxBonus = ComputeRichMaxBonus(richAzW, richHpW, richRunW);
            long rpcDeadline = Environment.TickCount64 + 25_000;
            var results = new List<Dictionary<string, object?>>(sequences.Count);

            for (int cIdx = 0; cIdx < sequences.Count; cIdx++)
            {
                var seq = sequences[cIdx];
                double sumScore = 0.0;
                int count = 0;
                int wins = 0;
                int errors = 0;
                string? firstError = null;
                int lethalCount = 0;
                int minLethalHp = int.MaxValue;

                for (int sIdx = 0; sIdx < crnSeeds.Count; sIdx++)
                {
                    if (Environment.TickCount64 >= rpcDeadline && count > 0)
                        break;
                    ulong seed = crnSeeds[sIdx];
                    try
                    {
                        if (!RestoreCachedCombat(history))
                        {
                            errors++;
                            firstError ??= $"restore_failed:{_lastRestoreFailReason}";
                            continue;
                        }

                        var player = _runState!.Players[0];
                        var preCs = CombatManager.Instance.DebugOnlyGetState();
                        if (preCs == null || player.Creature == null || player.Creature.IsDead)
                        {
                            errors++;
                            firstError ??= "pre_state_invalid";
                            continue;
                        }

                        if (HasPendingSelection)
                        {
                            AutoResolvePendingSelections(player, preCs);
                            preCs = CombatManager.Instance.DebugOnlyGetState();
                            if (preCs == null || player.Creature == null || player.Creature.IsDead)
                            {
                                errors++;
                                firstError ??= "pre_state_invalid_after_sel";
                                continue;
                            }
                        }

                        int rootWeightedEhp = SumWeightedEnemyHp(preCs);
                        int rootMaxSteam = GetMaxSteamEruption(preCs, out _);
                        int rootMaxAsleep = GetMaxAsleepBoss(preCs);
                        int curPotsUsed = potionsUsedThisCombat;
                        bool rolloutPotUsed = false;
                        float potionCost = 0f;

                        // Reshuffle draw pile + combat RNG BEFORE executing the sequence (strict CRN fair play!)
                        ReshuffleAndReseedMidCombat(seed);

                        bool seqFailed = false;
                        bool didEndTurn = false;
                        bool playedAnyCard = false;
                        bool immediateEnded = false;
                        for (int ai = 0; ai < seq.Actions.Count; ai++)
                        {
                            var stepAct = seq.Actions[ai];
                            var stepCs = CombatManager.Instance.DebugOnlyGetState();
                            if (stepAct.Action == "use_potion" && stepCs != null)
                            {
                                potionCost += ComputePotionConservationCost(
                                    stepCs, player, stepAct.GetIntArg("potion_index", -1),
                                    act, roomType, curPotsUsed);
                                curPotsUsed++;
                            }

                            if (!ExecuteCandidateAction(player, stepAct))
                            {
                                // If a later action in a sequence failed due to unexpected RNG target death,
                                // treat remaining Turn 1 as rollout-completed rather than discarding the seed!
                                if (ai == 0)
                                {
                                    seqFailed = true;
                                    firstError ??= $"seq0_failed:{stepAct.Action}(ci={stepAct.GetIntArg("card_index")},ti={stepAct.GetIntArg("target_index")})";
                                }
                                break;
                            }
                            if (stepAct.Action == "play_card") playedAnyCard = true;
                            if (stepAct.Action == "end_turn") didEndTurn = true;

                            if (HasPendingSelection)
                                AutoResolvePendingSelections(player, CombatManager.Instance.DebugOnlyGetState());

                            var postStepCs = CombatManager.Instance.DebugOnlyGetState();
                            if (IsCombatVictory(player, postStepCs) || IsPlayerDefeated(player))
                            {
                                immediateEnded = true;
                                break;
                            }
                        }

                        if (seqFailed)
                        {
                            errors++;
                            continue;
                        }

                        var postSeqCs = CombatManager.Instance.DebugOnlyGetState();
                        if (immediateEnded && IsCombatVictory(player, postSeqCs))
                        {
                            int hp = Math.Max(0, player.Creature?.CurrentHp ?? 0);
                            lethalCount++;
                            if (hp < minLethalHp) minLethalHp = hp;
                            float sc = ScoreVictory(hp, didEndTurn ? 1 : 0, roomType, richMaxBonus) + (didEndTurn ? 0f : 5f) - potionCost;
                            if (!float.IsFinite(sc)) { errors++; continue; }
                            sumScore += sc;
                            count++;
                            wins++;
                            continue;
                        }
                        if (immediateEnded && IsPlayerDefeated(player))
                        {
                            int remEhp = SumWeightedEnemyHp(postSeqCs);
                            float sc = ScoreDefeat(1, effHorizon, roomType, bossId, postSeqCs, remEhp, rootWeightedEhp, player) - potionCost;
                            if (!float.IsFinite(sc)) { errors++; continue; }
                            sumScore += sc;
                            count++;
                            continue;
                        }

                        int turnsTaken = didEndTurn ? 1 : 0;
                        bool endedDuringRollout = false;
                        if (!didEndTurn)
                        {
                            // For branching prefixes (e.g. Coolheaded/Skim/Seek), finish Turn 1 with RolloutPlayTurn!
                            if (!seq.IsCompleteTurn)
                            {
                                RolloutPlayTurn(player, act, floor, roomType, bossId, azPolW, turnAlreadyPlayedCard: playedAnyCard);
                                if (HasPendingSelection)
                                    AutoResolvePendingSelections(player, CombatManager.Instance.DebugOnlyGetState());
                            }
                            var preEndCs = CombatManager.Instance.DebugOnlyGetState();
                            if (IsCombatVictory(player, preEndCs))
                            {
                                int hp0 = Math.Max(0, player.Creature?.CurrentHp ?? 0);
                                lethalCount++;
                                if (hp0 < minLethalHp) minLethalHp = hp0;
                                endedDuringRollout = true;
                            }
                            else if (IsPlayerDefeated(player))
                            {
                                endedDuringRollout = true;
                            }
                            else
                            {
                                bool turnEnded = FastEndTurn(player);
                                turnsTaken = 1;
                                if (HasPendingSelection)
                                    AutoResolvePendingSelections(player, CombatManager.Instance.DebugOnlyGetState());
                                if (!turnEnded)
                                    endedDuringRollout = true;
                            }
                        }

                        // Capture lightweight Turn-1 EOT prior (with WG race & Lagavulin sleep guards)
                        float t1EotScore = 0f;
                        bool hasT1Eot = false;
                        if (!endedDuringRollout)
                        {
                            var t1Cs = CombatManager.Instance.DebugOnlyGetState();
                            if (t1Cs != null && !IsCombatVictory(player, t1Cs) && !IsPlayerDefeated(player))
                            {
                                t1EotScore = ScoreOngoingHorizon(t1Cs, player, act, floor, roomType, bossId, 0f, 0f, 0f);
                                if (rootMaxSteam > 0)
                                {
                                    int t1Rem = SumWeightedEnemyHp(t1Cs);
                                    int dmgProg = Math.Max(0, rootWeightedEhp - t1Rem);
                                    float raceW = rootMaxSteam >= 32 ? 7.5f : (rootMaxSteam >= 20 ? 5.0f : 3.0f);
                                    t1EotScore += dmgProg * raceW;
                                }
                                if (rootMaxAsleep >= 2)
                                {
                                    int curAsleep = GetMaxAsleepBoss(t1Cs);
                                    if (curAsleep == 0)
                                        t1EotScore -= 380f * (rootMaxAsleep - 1);
                                }
                                hasT1Eot = float.IsFinite(t1EotScore);
                            }
                        }

                        // Additional `horizon` turns (+2 extension while WaterfallGiant is AboutToBlow!)
                        for (int t = 0;
                             (t < effHorizon || (t < effHorizon + 2 && HasAboutToBlowEnemy(CombatManager.Instance.DebugOnlyGetState())))
                             && !endedDuringRollout;
                             t++)
                        {
                            var stepCs = CombatManager.Instance.DebugOnlyGetState();
                            if (IsCombatVictory(player, stepCs) || IsPlayerDefeated(player))
                                break;

                            if (HasPendingSelection)
                            {
                                AutoResolvePendingSelections(player, stepCs);
                                stepCs = CombatManager.Instance.DebugOnlyGetState();
                            }
                            if (IsCombatVictory(player, stepCs) || IsPlayerDefeated(player))
                                break;

                            if (roomType >= 1 && !rolloutPotUsed && stepCs != null)
                            {
                                float rPotCost = TryUseRolloutPotion(
                                    player, stepCs, act, roomType, t, curPotsUsed, ref rolloutPotUsed);
                                if (rolloutPotUsed)
                                {
                                    potionCost += rPotCost;
                                    curPotsUsed++;
                                    if (HasPendingSelection)
                                        AutoResolvePendingSelections(player, CombatManager.Instance.DebugOnlyGetState());
                                    if (IsCombatVictory(player, CombatManager.Instance.DebugOnlyGetState()) || IsPlayerDefeated(player))
                                        break;
                                }
                            }

                            RolloutPlayTurn(player, act, floor, roomType, bossId, azPolW, turnAlreadyPlayedCard: false);
                            if (IsCombatVictory(player, CombatManager.Instance.DebugOnlyGetState()) || IsPlayerDefeated(player))
                                break;
                            if (HasPendingSelection)
                                AutoResolvePendingSelections(player, CombatManager.Instance.DebugOnlyGetState());
                            if (!FastEndTurn(player))
                                break;
                            turnsTaken++;
                            if (HasPendingSelection)
                                AutoResolvePendingSelections(player, CombatManager.Instance.DebugOnlyGetState());
                        }

                        var finalCs = CombatManager.Instance.DebugOnlyGetState();
                        float finalScore;
                        if (IsCombatVictory(player, finalCs))
                        {
                            int hp = Math.Max(0, player.Creature?.CurrentHp ?? 0);
                            finalScore = ScoreVictory(hp, turnsTaken, roomType, richMaxBonus) - potionCost;
                            if (hasT1Eot)
                                finalScore += 0.02f * t1EotScore;
                            wins++;
                        }
                        else if (IsPlayerDefeated(player))
                        {
                            int remEhp = SumWeightedEnemyHp(finalCs);
                            int effTurns = Math.Max(1, turnsTaken);
                            finalScore = ScoreDefeat(effTurns, effHorizon, roomType, bossId, finalCs, remEhp, rootWeightedEhp, player) - potionCost;
                            if (hasT1Eot && effTurns >= 2)
                                finalScore += 0.06f * t1EotScore;
                        }
                        else
                        {
                            finalScore = ScoreOngoingHorizon(
                                finalCs, player, act, floor, roomType, bossId,
                                richAzW, richHpW, richRunW) - potionCost;
                            if (hasT1Eot)
                                finalScore += 0.12f * t1EotScore;
                        }
                        if (!float.IsFinite(finalScore))
                        {
                            errors++;
                            continue;
                        }
                        sumScore += finalScore;
                        count++;
                    }
                    catch (Exception ex)
                    {
                        errors++;
                        firstError ??= $"ex:{ex.GetType().Name}:{ex.Message}";
                    }
                }

                bool isLethal = count > 0 && lethalCount == count;
                var row = new Dictionary<string, object?>
                {
                    ["candidate_idx"] = cIdx,
                    ["sum_score"] = sumScore,
                    ["mean_score"] = count > 0 ? sumScore / count : 0.0,
                    ["count"] = count,
                    ["wins"] = wins,
                    ["lethal"] = isLethal,
                    ["lethal_hp"] = isLethal ? minLethalHp : 0,
                    ["errors"] = errors,
                };
                if (firstError != null)
                    row["first_error"] = firstError;
                results.Add(row);
            }

            return new Dictionary<string, object?>
            {
                ["type"] = "eval_combat_sequences_result",
                ["results"] = results,
            };
        }
        finally
        {
            _fastMode = prevFastMode;
            _suppressLogs = prevSuppressLogs;
            SetEngineLogLevel(prevFastMode);
        }
    }

    /// <summary>
    /// Debug helper: extract live 96-dim obs + 736-dim rich combat features and run RichAzNetEnsemble.
    /// </summary>
    public Dictionary<string, object?> DebugExtractFeatures(int act, int floor, int roomType, int bossId)
    {
        try
        {
            if (_runState == null || _runState.Players.Count == 0)
                return Error("No run in progress");

            var player = _runState.Players[0];
            var combatState = CombatManager.Instance.DebugOnlyGetState();
            if (combatState == null)
                return Error("Not in combat");

            EnsureNeuralModelsLoaded();

            var obs96 = new float[CombatFeatureExtractor.OBS_DIM];
            var azObs96 = new float[CombatFeatureExtractor.OBS_DIM];
            var rich736 = new float[CombatFeatureExtractor.RICH_DIM];
            CombatFeatureExtractor.ExtractObs96(combatState, player, act, floor, roomType, bossId, azObs96);
            CombatFeatureExtractor.ExtractRichCombat736(combatState, player, act, floor, roomType, bossId, rich736);
            Array.Copy(rich736, 0, obs96, 0, CombatFeatureExtractor.OBS_DIM);

            float pCw = 0.5f, hpDelta = 0f, pRw = 0.5f;
            if (_richAzNet != null)
            {
                (pCw, hpDelta, pRw) = _richAzNet.Eval(rich736);
            }

            return new Dictionary<string, object?>
            {
                ["type"] = "debug_extract_features_result",
                ["obs_96"] = obs96,
                ["az_obs_96"] = azObs96,
                ["rich_736"] = rich736,
                ["rich_az"] = new float[] { pCw, hpDelta, pRw },
            };
        }
        catch (Exception ex)
        {
            return ErrorWithTrace("debug_extract_features failed", ex);
        }
    }

    // ─── Fast Zero-JSON In-Engine Action Execution ───

    private bool ExecuteReplayAction(Player player, ReplayAction act, bool isTransition)
    {
        switch (act.Action)
        {
            case "select_map_node":
            {
                int col = act.GetIntArg("col", -1);
                int row = act.GetIntArg("row", -1);
                if (col < 0 || row < 0) return false;
                ResetRoomTracking(player);
                WaitForActionExecutor();
                _syncCtx.Pump();
                var coord = new MapCoord((byte)col, (byte)row);
                CapturePreRoomEntry("coord", col, row);
                RunManager.Instance.EnterMapCoord(coord).GetAwaiter().GetResult();
                _syncCtx.Pump();
                WaitForActionExecutor();
                return true;
            }
            case "play_card":
                return FastPlayCard(player, act.GetIntArg("card_index", -1), act.GetIntArg("target_index", -1));
            case "use_potion":
                return FastUsePotion(player, act.GetIntArg("potion_index", -1), act.GetIntArg("target_index", -1));
            case "end_turn":
                return FastEndTurn(player);
            case "select_cards":
            case "card_select":
                if (isTransition) goto default;
                return FastSelectCards(act.GetIntArrayArg("indices"));
            case "skip_select":
                if (isTransition) goto default;
                return FastSkipSelect();
            case "select_card_reward":
                if (isTransition || !_cardSelector.HasPendingReward) goto default;
                return FastSelectCardReward(act.GetIntArg("card_index", 0));
            case "skip_card_reward":
                if (isTransition || !_cardSelector.HasPendingReward) goto default;
                return FastSkipCardReward();
            default:
            {
                if (!isTransition && string.IsNullOrEmpty(act.Action))
                    return true;
                var resp = ExecuteAction(act.Action, act.Args);
                return !(resp.TryGetValue("type", out var tObj) && string.Equals(tObj as string, "error", StringComparison.Ordinal));
            }
        }
    }

    private bool ExecuteCandidateAction(Player player, ReplayAction cand)
    {
        return cand.Action switch
        {
            "play_card" => FastPlayCard(player, cand.GetIntArg("card_index", -1), cand.GetIntArg("target_index", -1)),
            "use_potion" => FastUsePotion(player, cand.GetIntArg("potion_index", -1), cand.GetIntArg("target_index", -1)),
            "end_turn" => FastEndTurn(player),
            "select_cards" or "card_select" => FastSelectCards(cand.GetIntArrayArg("indices")),
            "skip_select" => FastSkipSelect(),
            _ => false,
        };
    }

    private bool FastPlayCard(Player player, int cardIndex, int targetIndex)
    {
        if (HasPendingSelection) return false;
        var pcs = player.PlayerCombatState;
        if (pcs == null) return false;
        var hand = pcs.Hand.Cards;
        if (cardIndex < 0 || cardIndex >= hand.Count) return false;

        var card = hand[cardIndex];
        if (IsEngineStallCard(card.Id.Entry.ToUpperInvariant()))
            return false;
        if (card.CurrentStarCost > 0 && pcs.Stars < card.CurrentStarCost)
            return false;

        Creature? target = null;
        if (card.TargetType == TargetType.AnyEnemy)
        {
            var cs = CombatManager.Instance.DebugOnlyGetState();
            if (cs == null) return false;
            var alive = GetAliveEnemies(cs);
            if (targetIndex >= 0 && targetIndex < alive.Count)
                target = alive[targetIndex];
            else if (alive.Count == 1)
                target = alive[0];
            else
                return false;
        }

        if (!card.CanPlay(out _, out _))
            return false;

        int handCountBefore = hand.Count;
        var playAction = new PlayCardAction(card, target);
        RunManager.Instance.ActionQueueSet.EnqueueWithoutSynchronizing(playAction);
        WaitForActionExecutor();
        _syncCtx.Pump();

        if (HasPendingSelection || !CombatManager.Instance.IsInProgress)
            return true;

        var handAfter = pcs.Hand.Cards;
        if (handAfter.Count == handCountBefore && cardIndex < handAfter.Count && ReferenceEquals(handAfter[cardIndex], card))
            return false;

        return true;
    }

    private bool FastUsePotion(Player player, int potionIndex, int targetIndex)
    {
        if (HasPendingSelection) return false;
        var potionsList = player.Potions?.ToList();
        if (potionsList == null || potionIndex < 0 || potionIndex >= potionsList.Count)
            return false;

        var potion = potionsList[potionIndex];
        if (potion == null) return false;

        Creature? target = null;
        var tt = potion.TargetType;
        if (tt == TargetType.Self || tt == TargetType.TargetedNoCreature)
        {
            target = player.Creature;
        }
        else if (tt == TargetType.AnyEnemy)
        {
            var cs = CombatManager.Instance.DebugOnlyGetState();
            if (cs == null) return false;
            var alive = GetAliveEnemies(cs);
            if (targetIndex >= 0 && targetIndex < alive.Count)
                target = alive[targetIndex];
            else if (alive.Count == 1)
                target = alive[0];
            else
                return false;
        }

        var action = new UsePotionAction(potion, target, CombatManager.Instance.IsInProgress);
        RunManager.Instance.ActionQueueSet.EnqueueWithoutSynchronizing(action);
        WaitForActionExecutor();
        _syncCtx.Pump();

        if (_cardSelector.HasPending || _cardSelector.HasPendingReward)
            return true;

        var afterPotions = player.Potions?.ToList();
        if (afterPotions != null && afterPotions.Contains(potion))
        {
            try
            {
                PotionCmd.Discard(potion).GetAwaiter().GetResult();
                _syncCtx.Pump();
            }
            catch { }
        }
        return true;
    }

    private bool FastSelectCards(int[] indices)
    {
        if (!_cardSelector.HasPending)
            return false;
        _cardSelector.ResolvePendingByIndices(indices);
        _syncCtx.Pump();
        WaitForActionExecutor();
        if (CombatManager.Instance.IsInProgress && !IsPlayPhase() && !HasPendingSelection)
            SpinWaitForCombatStable();
        return true;
    }

    private bool FastSkipSelect()
    {
        if (_cardSelector.HasPending)
        {
            _cardSelector.CancelPending();
            _syncCtx.Pump();
            WaitForActionExecutor();
            if (CombatManager.Instance.IsInProgress && !IsPlayPhase() && !HasPendingSelection)
                SpinWaitForCombatStable();
        }
        return true;
    }

    private bool FastSelectCardReward(int cardIndex)
    {
        if (!_cardSelector.HasPendingReward)
            return false;
        _cardSelector.ResolveReward(cardIndex);
        WaitForRewardConsumed();
        _syncCtx.Pump();
        WaitForActionExecutor();
        if (CombatManager.Instance.IsInProgress && !IsPlayPhase() && !HasPendingSelection)
            SpinWaitForCombatStable();
        return true;
    }

    private bool FastSkipCardReward()
    {
        if (_cardSelector.HasPendingReward)
        {
            _cardSelector.SkipReward();
            WaitForRewardConsumed();
            _syncCtx.Pump();
            WaitForActionExecutor();
            if (CombatManager.Instance.IsInProgress && !IsPlayPhase() && !HasPendingSelection)
                SpinWaitForCombatStable();
        }
        return true;
    }

    private bool FastEndTurn(Player player)
    {
        if (HasPendingSelection)
            return false;

        if (!IsPlayPhase())
        {
            _syncCtx.Pump();
            if (!IsPlayPhase())
            {
                if (!CombatManager.Instance.IsInProgress || player.Creature == null || player.Creature.IsDead)
                    return true;
                var preStart = Environment.TickCount64;
                var preDeadline = preStart + 100;
                var preSpinner = new SpinWait();
                while (!IsPlayPhase() && CombatManager.Instance.IsInProgress && !player.Creature.IsDead && !HasPendingSelection)
                {
                    _syncCtx.Pump();
                    if (IsPlayPhase() || !CombatManager.Instance.IsInProgress || player.Creature.IsDead || HasPendingSelection)
                        break;
                    if (Environment.TickCount64 >= preDeadline) break;
                    AdaptiveWaitStep(ref preSpinner, preStart);
                }
                if (!IsPlayPhase())
                    return !CombatManager.Instance.IsInProgress || player.Creature.IsDead || HasPendingSelection;
            }
        }

        WaitForActionExecutor();
        int prevRound = CombatManager.Instance.DebugOnlyGetState()?.RoundNumber ?? 0;
        _turnStarted.Reset();
        _combatEnded.Reset();

        YieldPatches.SuppressYield = true;
        try
        {
            PlayerCmd.EndTurn(player, canBackOut: false);
            var startTick = Environment.TickCount64;
            var deadline = startTick + 1500;
            var spinner = new SpinWait();
            while (true)
            {
                _syncCtx.Pump();
                if (!CombatManager.Instance.IsInProgress || player.Creature == null || player.Creature.IsDead || HasPendingSelection)
                    break;
                int curRound = CombatManager.Instance.DebugOnlyGetState()?.RoundNumber ?? prevRound;
                if (curRound > prevRound && IsPlayPhase()) break;
                if (_turnStarted.IsSet && IsPlayPhase()) break;
                if (Environment.TickCount64 >= deadline) break;
                AdaptiveWaitStep(ref spinner, startTick);
            }
        }
        finally
        {
            YieldPatches.SuppressYield = false;
        }

        int postRound = CombatManager.Instance.DebugOnlyGetState()?.RoundNumber ?? prevRound;
        if (postRound > prevRound && IsPlayPhase())
            return true;

        if (CombatManager.Instance.IsInProgress && !IsPlayPhase() &&
            player.Creature != null && !player.Creature.IsDead && !HasPendingSelection)
        {
            return false;
        }
        return true;
    }

    // ─── In-Process Card Selection Resolution (Rollouts & Candidate Prompts) ───

    private void AutoResolvePendingSelections(Player player, CombatState? combatState)
    {
        for (int guard = 0; guard < 8 && HasPendingSelection; guard++)
        {
            if (_cardSelector.HasPending && _cardSelector.PendingOptions != null)
            {
                var opts = _cardSelector.PendingOptions;
                int minSel = Math.Clamp(_cardSelector.PendingMinSelect, 0, opts.Count);
                int maxSel = Math.Clamp(_cardSelector.PendingMaxSelect, minSel, opts.Count);
                string modeLow = (_cardSelector.PendingSelectMode ?? "").ToLowerInvariant();
                string promptLow = (_cardSelector.PendingPrompt ?? "").ToLowerInvariant();

                bool isNegative = modeLow == "remove" ||
                                  promptLow.Contains("discard") ||
                                  promptLow.Contains("exhaust") ||
                                  promptLow.Contains("recycle") ||
                                  promptLow.Contains("remove");

                int energy = player.PlayerCombatState?.Energy ?? 0;
                int totalInc = EstimateTotalIncomingDamage(combatState, player);
                int needBlock = Math.Max(0, totalInc - (player.Creature?.Block ?? 0));

                var scored = new (int idx, float score)[opts.Count];
                for (int i = 0; i < opts.Count; i++)
                {
                    float s = ScoreCardForSelection(opts[i], energy, needBlock, modeLow == "upgrade");
                    scored[i] = (i, s);
                }

                if (isNegative)
                {
                    // Pick worst cards (lowest score first)
                    Array.Sort(scored, static (a, b) => a.score.CompareTo(b.score));
                    int pickCount = minSel;
                    if (minSel == 0 && maxSel > 0)
                    {
                        // Optional discard/exhaust (e.g. Gambler's Brew): discard junk (Status/Curse/Wither)
                        for (int i = 0; i < scored.Length && pickCount < maxSel; i++)
                        {
                            if (scored[i].score < -50f) pickCount++;
                            else break;
                        }
                    }
                    var chosen = new int[pickCount];
                    for (int i = 0; i < pickCount; i++) chosen[i] = scored[i].idx;
                    _cardSelector.ResolvePendingByIndices(chosen);
                }
                else
                {
                    // Pick best cards (highest score first)
                    Array.Sort(scored, static (a, b) => b.score.CompareTo(a.score));
                    int pickCount = Math.Max(minSel, maxSel);
                    if (minSel == 0)
                    {
                        pickCount = 0;
                        for (int i = 0; i < scored.Length && pickCount < maxSel; i++)
                        {
                            if (scored[i].score > 0f) pickCount++;
                            else break;
                        }
                    }
                    var chosen = new int[pickCount];
                    for (int i = 0; i < pickCount; i++) chosen[i] = scored[i].idx;
                    _cardSelector.ResolvePendingByIndices(chosen);
                }

                _syncCtx.Pump();
                WaitForActionExecutor();
            }
            else if (_cardSelector.HasPendingReward && _cardSelector.PendingRewardCards != null)
            {
                var rewardCards = _cardSelector.PendingRewardCards;
                int bestIdx = 0;
                float bestScore = float.NegativeInfinity;
                int energy = player.PlayerCombatState?.Energy ?? 0;
                int needBlock = Math.Max(0, EstimateTotalIncomingDamage(combatState, player) - (player.Creature?.Block ?? 0));
                for (int i = 0; i < rewardCards.Count; i++)
                {
                    float s = ScoreCardForSelection(rewardCards[i].Card, energy, needBlock, forUpgrade: false);
                    if (s > bestScore)
                    {
                        bestScore = s;
                        bestIdx = i;
                    }
                }
                _cardSelector.ResolveReward(bestIdx);
                _syncCtx.Pump();
                WaitForActionExecutor();
            }
            else if (_pendingBundles != null && _pendingBundleTcs != null && !_pendingBundleTcs.Task.IsCompleted)
            {
                var chosen = _pendingBundles.Count > 0 ? _pendingBundles[0] : Array.Empty<CardModel>();
                var tcs = _pendingBundleTcs;
                _pendingBundles = null;
                _pendingBundleTcs = null;
                tcs.TrySetResult(chosen);
                _syncCtx.Pump();
                WaitForActionExecutor();
            }
            else
            {
                break;
            }
        }
    }

    private static float ScoreCardForSelection(CardModel card, int energy, int needBlock, bool forUpgrade)
    {
        if (card.Type == CardType.Status || card.Type == CardType.Curse)
            return -500f;
        if (card.Keywords != null && card.Keywords.Contains(CardKeyword.Unplayable))
            return -400f;

        string id = card.Id.Entry;
        int cost = card.EnergyCost?.GetResolved() ?? 0;
        float score = 20f;

        if (card.Type == CardType.Power) score += 220f;
        if (IsCoreScalingPower(id)) score += 160f;
        if (IsHighValueUtilityCard(id)) score += 120f;
        if (card.GainsBlock && needBlock > 0) score += 90f;
        if (card.Rarity == CardRarity.Rare) score += 45f;
        else if (card.Rarity == CardRarity.Uncommon) score += 20f;
        if (card.IsUpgraded && !forUpgrade) score += 30f;
        if (forUpgrade && card.IsUpgraded) score -= 200f;
        if (card.IsBasicStrikeOrDefend) score -= 60f;
        if (cost == 0) score += 50f;
        else if (cost <= energy) score += 30f;
        else score -= 15f * (cost - energy);

        return score;
    }

    // ─── In-Engine Rollout Policy (InRustAzNet + Compact Tactical Scoring) ───

    private readonly struct EnemyMeta
    {
        public readonly int AliveIdx;
        public readonly Creature Creature;
        public readonly int Hp;
        public readonly int MaxHp;
        public readonly int Block;
        public readonly int EffHp;
        public readonly int IncDmg;
        public readonly bool Intangible;
        public readonly bool Artifact;
        public readonly int WitheringPresence;
        public readonly bool CrabRage;
        public readonly bool Invincible;
        public readonly bool Minion;
        public readonly bool IsQueen;
        public readonly bool IsAmalgam;
        public readonly bool Vulnerable;
        public readonly bool Weak;
        public readonly int Enrage;
        public readonly int Thorns;
        public readonly int Adaptable;
        public readonly int Plow;
        public readonly int Asleep;
        public readonly int TaintedOnSkill;
        public readonly int SteamEruption;
        public readonly int Sandpit;
        public readonly int Skittish;
        public readonly int HardenedShell;
        public readonly int IncHits;
        public EnemyMeta(int aliveIdx, Creature c, int incDmg, int incHits)
        {
            AliveIdx = aliveIdx;
            Creature = c;
            Hp = c.CurrentHp;
            MaxHp = c.MaxHp;
            Block = c.Block;
            EffHp = Hp + Block;
            IncDmg = incDmg;
            IncHits = incHits;

            bool intang = false, art = false, crab = false, inv = Hp >= 999999, minion = false, vuln = false, weak = false;
            int wither = 0, enrage = 0, thorns = 0, adaptable = 0, plow = 0, asleep = 0;
            int taintedOnSkill = 0, steamEruption = 0, sandpit = 0, skittish = 0, hardenedShell = 0;
            if (c.Powers != null)
            {
                foreach (var pw in c.Powers)
                {
                    if (pw == null) continue;
                    if (pw is IntangiblePower) intang = pw.Amount > 0;
                    else if (pw is ArtifactPower) art = pw.Amount > 0;
                    else if (pw is WitheringPresencePower) wither = pw.Amount;
                    else if (pw is CrabRagePower) crab = true;
                    else if (pw is MinionPower) minion = true;
                    else
                    {
                        var pe = pw.Id.Entry.ToUpperInvariant();
                        if (pe == "VULNERABLE_POWER") vuln = pw.Amount > 0;
                        else if (pe == "WEAK_POWER") weak = pw.Amount > 0;
                        else if (pe.Contains("INVINCIBLE") || pe.Contains("ABOUT_TO_BLOW")) inv = true;
                        else if (pe.Contains("WITHERING_PRESENCE")) wither = pw.Amount;
                        else if (pe.Contains("INTANGIBLE")) intang = pw.Amount > 0;
                        else if (pe.Contains("CRAB_RAGE")) crab = true;
                        else if (pe.Contains("ENRAGE")) enrage += pw.Amount;
                        else if (pe.Contains("THORNS") || pe.Contains("SHARP_HIDE")) thorns += pw.Amount;
                        else if (pe.Contains("ADAPTABLE")) adaptable += pw.Amount;
                        else if (pe.Contains("PLOW")) plow = Math.Max(plow, pw.Amount);
                        else if (pe.Contains("ASLEEP") || pe.Contains("SLUMBER")) asleep = Math.Max(asleep, pw.Amount);
                        else if (pe.Contains("VITAL_SPARK") || pe.Contains("TAINTED_ON_SKILL")) taintedOnSkill += Math.Max(1, pw.Amount);
                        else if (pe.Contains("STEAM_ERUPTION")) steamEruption = Math.Max(steamEruption, pw.Amount);
                        else if (pe.Contains("SANDPIT")) sandpit = (sandpit == 0) ? pw.Amount : Math.Min(sandpit, pw.Amount);
                        else if (pe.Contains("SKITTISH")) skittish = Math.Max(skittish, pw.Amount);
                        else if (pe.Contains("HARDENED_SHELL")) hardenedShell = Math.Max(hardenedShell, pw.Amount);
                    }
                }
            }

            Intangible = intang;
            Artifact = art;
            WitheringPresence = wither;
            CrabRage = crab;
            Invincible = inv;
            Minion = minion;
            Vulnerable = vuln;
            Weak = weak;
            Enrage = enrage;
            Thorns = thorns;
            Adaptable = adaptable;
            Plow = plow;
            Asleep = asleep;
            TaintedOnSkill = taintedOnSkill;
            SteamEruption = steamEruption;
            Sandpit = sandpit;
            Skittish = skittish;
            HardenedShell = hardenedShell;

            string mId = c.Monster?.Id.Entry ?? "";
            IsQueen = mId.Contains("QUEEN", StringComparison.OrdinalIgnoreCase);
            IsAmalgam = mId.Contains("AMALGAM", StringComparison.OrdinalIgnoreCase);
        }
    }

    private readonly struct RolloutCand
    {
        public readonly bool IsEndTurn;
        public readonly int HandIdx;
        public readonly int TargetIdx;
        public readonly float TacScore;
        public readonly bool WitherGuarded;

        public RolloutCand(bool isEndTurn, int handIdx, int targetIdx, float tacScore, bool witherGuarded)
        {
            IsEndTurn = isEndTurn;
            HandIdx = handIdx;
            TargetIdx = targetIdx;
            TacScore = tacScore;
            WitherGuarded = witherGuarded;
        }
    }

    private void RolloutPlayTurn(Player player, int act, int floor, int roomType, int bossId, float azPolW, bool turnAlreadyPlayedCard = false)
    {
        const int maxPlaysPerTurn = 24;
        var seenCards = new HashSet<(string id, int cost, bool upg, bool isBound)>();
        var cands = new List<RolloutCand>(16);
        var azNet = _inRustAzNet;
        Span<float> obs96 = stackalloc float[CombatFeatureExtractor.OBS_DIM];
        Span<float> act32 = stackalloc float[CombatFeatureExtractor.ACT_DIM];
        int hDim = azNet?.HiddenDim ?? 0;
        Span<float> hObs = (hDim > 0 && hDim <= 512)
            ? stackalloc float[hDim]
            : (hDim > 512 ? new float[hDim].AsSpan() : Span<float>.Empty);
        Span<float> logitsStack = stackalloc float[64];

        for (int step = 0; step < maxPlaysPerTurn; step++)
        {
            var cs = CombatManager.Instance.DebugOnlyGetState();
            if (cs == null || !CombatManager.Instance.IsInProgress || player.Creature == null || player.Creature.IsDead)
                break;

            if (HasPendingSelection)
            {
                AutoResolvePendingSelections(player, cs);
                cs = CombatManager.Instance.DebugOnlyGetState();
                if (cs == null || !CombatManager.Instance.IsInProgress || player.Creature == null || player.Creature.IsDead)
                    break;
            }

            if (!IsPlayPhase())
                break;

            var pcs = player.PlayerCombatState;
            if (pcs == null) break;
            var hand = pcs.Hand.Cards;
            if (hand.Count == 0) break;

            var alive = GetAliveEnemies(cs);
            if (alive.Count == 0 && AllEnemiesDead(cs)) break;
            int totalEffEnemyHp = SumWeightedEnemyHp(cs);

            var playerCreatures = cs.PlayerCreatures?.ToList();
            var enemies = new EnemyMeta[alive.Count];
            int totalIncDmg = 0;
            int totalIncHits = 0;
            int totalTaintedOnSkill = 0;
            int maxSteamEruption = 0;
            int enemySandpit = 0;
            bool witheringAtOne = false;
            bool allEnemiesIntangible = alive.Count > 0;
            bool anyEnrage = false;
            int maxEnrage = 0;
            bool hasAsleepBoss = false;
            int crabAliveCount = 0;
            int maxCrabHp = 0;
            bool hasQueen = false;

            for (int ei = 0; ei < alive.Count; ei++)
            {
                int inc = GetEnemyIncomingDamageAndHits(alive[ei], playerCreatures, out int ihits);
                var em = new EnemyMeta(ei, alive[ei], inc, ihits);
                enemies[ei] = em;
                totalIncDmg += inc;
                totalIncHits += ihits;
                totalTaintedOnSkill += em.TaintedOnSkill;
                if (em.SteamEruption > maxSteamEruption) maxSteamEruption = em.SteamEruption;
                if (em.Sandpit > 0) enemySandpit = (enemySandpit == 0) ? em.Sandpit : Math.Min(enemySandpit, em.Sandpit);
                if (em.WitheringPresence == 1) witheringAtOne = true;
                if (!em.Intangible) allEnemiesIntangible = false;
                if (em.Enrage > 0) { anyEnrage = true; if (em.Enrage > maxEnrage) maxEnrage = em.Enrage; }
                if (em.Asleep > 0 && em.Hp > 40) hasAsleepBoss = true;
                if (em.CrabRage)
                {
                    crabAliveCount++;
                    if (em.Hp > maxCrabHp) maxCrabHp = em.Hp;
                }
                if (em.IsQueen) hasQueen = true;
            }

            int playerStr = 0, playerDex = 0, playerFocus = 0, playerBuffer = 0, playerSandpit = enemySandpit;
            int playerMetallicize = 0, playerPlating = 0, playerEchoForm = 0;
            bool playerWeak = false, playerVuln = false, playerFrail = false, playerArtifact = false, playerRetainsBlock = false;
            if (player.Creature.Powers != null)
            {
                foreach (var pw in player.Creature.Powers)
                {
                    if (pw == null) continue;
                    if (pw is FocusPower) playerFocus += pw.Amount;
                    else if (pw is BufferPower) playerBuffer += pw.Amount;
                    else if (pw is ArtifactPower) playerArtifact = pw.Amount > 0;
                    else
                    {
                        var pe = pw.Id.Entry.ToUpperInvariant();
                        if (pe == "STRENGTH_POWER") playerStr += pw.Amount;
                        else if (pe == "DEXTERITY_POWER") playerDex += pw.Amount;
                        else if (pe == "WEAK_POWER") playerWeak = pw.Amount > 0;
                        else if (pe == "VULNERABLE_POWER") playerVuln = pw.Amount > 0;
                        else if (pe == "FRAIL_POWER") playerFrail = pw.Amount > 0;
                        else if (pe == "METALLICIZE_POWER") playerMetallicize += pw.Amount;
                        else if (pe == "PLATING_POWER" || pe == "PLATED_ARMOR_POWER") playerPlating += pw.Amount;
                        else if (pe == "BLUR_POWER" || pe == "BARRICADE_POWER") playerRetainsBlock = true;
                        else if (pe.Contains("ECHO_FORM")) playerEchoForm += pw.Amount;
                        else if (pe.Contains("SANDPIT") && pw.Amount > 0)
                            playerSandpit = (playerSandpit == 0) ? pw.Amount : Math.Min(playerSandpit, pw.Amount);
                    }
                }
            }

            // Orb queue snapshot (passive Frost block + front orb for Evoke/Dark-guard scoring)
            var orbQueue = pcs.OrbQueue;
            int orbCount = orbQueue?.Orbs?.Count ?? 0;
            bool orbsFull = orbQueue != null && orbQueue.Capacity > 0 && orbCount >= orbQueue.Capacity;
            int passiveFrostBlock = 0;
            int frontOrbKind = 0; // 0=None, 1=Lightning, 2=Frost, 3=Dark, 4=Plasma, 5=Glass
            int frontOrbEvoke = 0;
            if (orbQueue?.Orbs != null && orbCount > 0)
            {
                for (int oi = 0; oi < orbCount; oi++)
                {
                    var orb = orbQueue.Orbs[oi];
                    if (orb == null) continue;
                    var oname = orb.GetType().Name;
                    int kind = oname.Contains("Lightning", StringComparison.OrdinalIgnoreCase) ? 1 :
                               oname.Contains("Frost", StringComparison.OrdinalIgnoreCase) ? 2 :
                               oname.Contains("Dark", StringComparison.OrdinalIgnoreCase) ? 3 :
                               oname.Contains("Plasma", StringComparison.OrdinalIgnoreCase) ? 4 :
                               oname.Contains("Glass", StringComparison.OrdinalIgnoreCase) ? 5 : 0;
                    if (oi == 0)
                    {
                        frontOrbKind = kind;
                        frontOrbEvoke = (int)orb.EvokeVal;
                    }
                    if (kind == 2) passiveFrostBlock += Math.Max(0, (int)orb.PassiveVal);
                }
            }
            bool frontIsChargedDark = frontOrbKind == 3 && frontOrbEvoke >= 16;

            int playerHp = player.Creature.CurrentHp;
            int playerBlock = player.Creature.Block;
            int projectedBlock = playerBlock + passiveFrostBlock + playerMetallicize + playerPlating;
            int unblockedInc = Math.Max(0, totalIncDmg - projectedBlock);
            bool facingLethal = unblockedInc >= playerHp && playerBuffer <= 0;

            // Check hand context (status count for Compact, extra energy usefulness for Turbo/Double Energy, Biased Cog + Artifact)
            int handStatusCount = 0;
            int totalPlayableCost = 0;
            bool biasedInHand = false;
            bool playablePowerInHand = false;
            for (int hi = 0; hi < hand.Count; hi++)
            {
                var hc = hand[hi];
                if (hc == null) continue;
                if (hc.Type == CardType.Status) handStatusCount++;
                var hcid = hc.Id.Entry.ToUpperInvariant();
                if (hcid == "BIASED_COGNITION") biasedInHand = true;
                if (hc.Type == CardType.Power && hcid != "SIGNAL_BOOST" && hc.CanPlay(out _, out _))
                    playablePowerInHand = true;
                if (hc.Type != CardType.Status && hc.Type != CardType.Curse)
                {
                    int hcCost = hc.EnergyCost?.CostsX == true ? pcs.Energy : Math.Max(0, hc.EnergyCost?.GetResolved() ?? 0);
                    totalPlayableCost += hcCost;
                }
            }
            bool energyUseful = totalPlayableCost > pcs.Energy;

            seenCards.Clear();
            cands.Clear();
            bool anyWitherGuarded = false;
            float bestTacScore = 0f;
            int bestTacIdx = 0;

            // Index 0 is always end_turn with tactical baseline 0
            cands.Add(new RolloutCand(isEndTurn: true, handIdx: -1, targetIdx: -1, tacScore: 0f, witherGuarded: false));

            for (int hi = 0; hi < hand.Count; hi++)
            {
                var card = hand[hi];
                if (IsEngineStallCard(card.Id.Entry.ToUpperInvariant()))
                    continue;
                if (card.CurrentStarCost > 0 && pcs.Stars < card.CurrentStarCost)
                    continue;
                if (!card.CanPlay(out _, out _))
                    continue;

                int resolvedCost = card.EnergyCost?.CostsX == true ? pcs.Energy : Math.Max(0, card.EnergyCost?.GetResolved() ?? 0);
                bool isBound = card.Affliction != null;
                if (!seenCards.Add((card.Id.Entry, resolvedCost, card.IsUpgraded, isBound)))
                    continue;

                bool hasUnboundDup = false;
                if (isBound)
                {
                    for (int uj = 0; uj < hand.Count; uj++)
                    {
                        if (uj == hi) continue;
                        var uc = hand[uj];
                        if (uc != null && uc.Affliction == null && uc.Id.Entry == card.Id.Entry &&
                            uc.IsUpgraded == card.IsUpgraded && uc.CanPlay(out _, out _))
                        {
                            hasUnboundDup = true;
                            break;
                        }
                    }
                }

                ReadCardQuickStats(card, pcs.Energy, out int baseDmg, out int hits, out int baseBlock, out int drawAmt, out int energyAmt);
                if (card.Id.Entry.Equals("BARRAGE", StringComparison.OrdinalIgnoreCase))
                    hits = orbCount;
                int estBlock = baseBlock > 0
                    ? Math.Max(0, (int)MathF.Floor((baseBlock + playerDex) * (playerFrail ? 0.75f : 1f)))
                    : 0;

                int targetIdx = -1;
                if (card.TargetType == TargetType.AnyEnemy)
                {
                    targetIdx = PickRolloutTarget(
                        enemies, hasQueen, crabAliveCount, maxCrabHp,
                        baseDmg, hits, playerStr, playerWeak, IsDebuffCard(card.Id.Entry));
                    if (targetIdx < 0) continue;
                }

                bool echoReady = playerEchoForm > 0 && !turnAlreadyPlayedCard && step == 0;
                float tacScore = ScoreRolloutCard(
                    card, resolvedCost, pcs.Energy, baseDmg, hits, estBlock, drawAmt, energyAmt,
                    targetIdx, enemies, totalEffEnemyHp, allEnemiesIntangible, anyEnrage, maxEnrage, hasAsleepBoss,
                    totalTaintedOnSkill, totalIncHits, maxSteamEruption,
                    crabAliveCount, maxCrabHp, playerHp, unblockedInc, facingLethal,
                    playerFocus, playerBuffer, playerStr, playerWeak, playerVuln, playerArtifact, playerRetainsBlock,
                    playerSandpit, orbCount, orbsFull, frontOrbKind, frontOrbEvoke, frontIsChargedDark,
                    handStatusCount, energyUseful, biasedInHand, playablePowerInHand, hasUnboundDup, echoReady,
                    witheringAtOne, out bool witherGuarded);
                if (witherGuarded) anyWitherGuarded = true;

                int idx = cands.Count;
                cands.Add(new RolloutCand(false, hi, targetIdx, tacScore, witherGuarded));
                if (tacScore > bestTacScore)
                {
                    bestTacScore = tacScore;
                    bestTacIdx = idx;
                }
            }

            if (cands.Count <= 1)
                break;

            int chosenCandIdx = bestTacIdx;

            // Blend with InRustAzNet factored policy unless obvious lethal (bestTacScore >= 2800)
            if (azNet != null && azPolW > 0f && bestTacScore < 2800f)
            {
                CombatFeatureExtractor.ExtractObs96(cs, player, act, floor, roomType, bossId, obs96);
                azNet.ComputeObsHidden(obs96, hObs);

                Span<float> logits = cands.Count <= logitsStack.Length
                    ? logitsStack.Slice(0, cands.Count)
                    : new float[cands.Count];
                float sumL = 0f;
                for (int ci = 0; ci < cands.Count; ci++)
                {
                    var rc = cands[ci];
                    CombatFeatureExtractor.ExtractActionFeats32(
                        cs, player,
                        rc.IsEndTurn ? "end_turn" : "play_card",
                        rc.HandIdx, rc.TargetIdx, act32);
                    float lg = azNet.ScoreAction(hObs, act32);
                    logits[ci] = lg;
                    sumL += lg;
                }

                float meanL = sumL / cands.Count;
                float bestBlend = float.NegativeInfinity;
                for (int ci = 0; ci < cands.Count; ci++)
                {
                    var rc = cands[ci];
                    // Protect Aeonglass WitheringPresence == 1 stop guard: never allow policy logit to override!
                    if (rc.WitherGuarded && rc.TacScore <= 0f)
                        continue;

                    float centered = Math.Clamp(logits[ci] - meanL, -6f, 6f);
                    float polBonus;
                    if (rc.WitherGuarded)
                        polBonus = Math.Min(azPolW * centered, 0f);
                    else if (rc.IsEndTurn && anyWitherGuarded)
                        polBonus = Math.Max(azPolW * centered, 0f);
                    else
                        polBonus = azPolW * centered;

                    float blended = rc.TacScore + polBonus;
                    if (blended > bestBlend)
                    {
                        bestBlend = blended;
                        chosenCandIdx = ci;
                    }
                }
            }

            var chosen = cands[chosenCandIdx];
            if (chosen.IsEndTurn)
                break;

            if (!FastPlayCard(player, chosen.HandIdx, chosen.TargetIdx))
                break;
        }
    }

    private static int PickRolloutTarget(
        EnemyMeta[] enemies,
        bool hasQueen,
        int crabAliveCount,
        int maxCrabHp,
        int baseDmg,
        int hits,
        int playerStr,
        bool playerWeak,
        bool isDebuff)
    {
        if (enemies.Length == 0) return -1;
        if (enemies.Length == 1) return 0;

        int bestIdx = -1;
        float bestPrio = float.NegativeInfinity;

        for (int i = 0; i < enemies.Length; i++)
        {
            ref readonly var e = ref enemies[i];
            if (e.Invincible) continue;
            if (hasQueen && e.IsAmalgam && !(isDebuff && e.IncDmg > 0 && !e.Weak && !e.Artifact)) continue;

            float prio = 0f;
            if (e.Intangible) prio -= 500f;
            if (e.Minion) prio -= 60f;

            int estDmg = EstimateDamageAgainst(baseDmg, hits, playerStr, playerWeak, e.Vulnerable, e.Intangible);

            if (isDebuff)
            {
                if (e.Artifact) prio -= 350f;
                prio += e.IncDmg * 18f + e.EffHp * 0.5f;
            }
            else if (crabAliveCount >= 2 && e.CrabRage)
            {
                // Kaiser Crab balanced arms: focus the higher-HP arm and higher attacker to avoid early Crab Rage
                prio += e.EffHp * 2.5f + e.IncDmg * 14f;
                if (e.Hp == maxCrabHp) prio += 80f;
                // Avoid killing one arm while the other arm is still high HP (> 55)
                if (estDmg >= e.EffHp)
                {
                    bool otherHighHp = false;
                    for (int j = 0; j < enemies.Length; j++)
                    {
                        if (j != i && enemies[j].CrabRage && enemies[j].Hp > 55)
                        {
                            otherHighHp = true;
                            break;
                        }
                    }
                    if (otherHighHp) prio -= 260f;
                }
            }
            else
            {
                // Kill priority first; for Skittish packs (Phantasmal Gardener), focus lowest-HP enemy cleanly
                if (!e.Intangible && estDmg >= e.EffHp)
                    prio += 450f + e.IncDmg * 12f;
                if (e.Skittish > 0)
                {
                    // Strong focus-fire on already-damaged / lowest-HP Skittish target; avoid proccing fresh Skittish
                    float hpMissing = Math.Max(0, e.MaxHp - e.Hp);
                    prio += hpMissing * 18f - e.EffHp * 6f + e.IncDmg * 5f;
                    if (e.Block >= e.Skittish) prio += 90f; // Already triggered Skittish this turn
                }
                else
                {
                    prio += e.IncDmg * 10f - e.EffHp * 0.8f;
                }
            }
            if (prio > bestPrio)
            {
                bestPrio = prio;
                bestIdx = i;
            }
        }

        return bestIdx >= 0 ? bestIdx : 0;
    }

    private static float ScoreRolloutCard(
        CardModel card,
        int resolvedCost,
        int currentEnergy,
        int baseDmg,
        int hits,
        int estBlock,
        int drawAmt,
        int energyAmt,
        int targetIdx,
        EnemyMeta[] enemies,
        int totalEffEnemyHp,
        bool allEnemiesIntangible,
        bool anyEnrage,
        int maxEnrage,
        bool hasAsleepBoss,
        int totalTaintedOnSkill,
        int totalIncHits,
        int maxSteamEruption,
        int crabAliveCount,
        int maxCrabHp,
        int playerHp,
        int unblockedInc,
        bool facingLethal,
        int playerFocus,
        int playerBuffer,
        int playerStr,
        bool playerWeak,
        bool playerVuln,
        bool playerArtifact,
        bool playerRetainsBlock,
        int playerSandpit,
        int orbCount,
        bool orbsFull,
        int frontOrbKind,
        int frontOrbEvoke,
        bool frontIsChargedDark,
        int handStatusCount,
        bool energyUseful,
        bool biasedInHand,
        bool playablePowerInHand,
        bool hasUnboundDup,
        bool echoReady,
        bool witheringAtOne,
        out bool witherGuarded)
    {
        witherGuarded = false;
        string id = card.Id.Entry.ToUpperInvariant();
        float score = 0f;

        // 0. Status & Curse cards: penalize heavily EXCEPT Beckon (-6 EOT HP), Frantic Escape (Sandpit)
        if (card.Type == CardType.Status || card.Type == CardType.Curse)
        {
            if (id == "BECKON") return 260f;
            if (id == "FRANTIC_ESCAPE")
            {
                if (playerSandpit == 1) return 850f;
                if (playerSandpit == 2) return 480f;
                if (playerSandpit == 3 && resolvedCost <= 1 && unblockedInc == 0) return 90f;
                witherGuarded = true;
                return -450f;
            }
            witherGuarded = true;
            return -450f;
        }
        // Never cast 0-energy X-cost cards (Tempest/Reinforced Body/Multi-Cast) unless upgraded, or 0-orb Barrage
        if ((id is "TEMPEST" or "REINFORCED_BODY" or "MULTI_CAST") && currentEnergy == 0 && !card.IsUpgraded)
        {
            witherGuarded = true;
            return -450f;
        }
        if (id == "BARRAGE" && orbCount == 0)
        {
            witherGuarded = true;
            return -450f;
        }
        int totalEnemyHp = totalEffEnemyHp;
        if (totalEnemyHp <= 0)
        {
            for (int i = 0; i < enemies.Length; i++) totalEnemyHp += enemies[i].Hp;
        }
        // 1. Scaling Powers (matching rust_sim/src/search.rs scale: 720..1650!)
        if (card.Type == CardType.Power)
        {
            float pBase;
            if (id == "BIASED_COGNITION")
            {
                if (playerArtifact) pBase = 1650f;
                else if (totalEnemyHp <= 195 || playerHp <= 28) pBase = 980f;
                else if (totalEnemyHp > 220) pBase = -320f;
                else pBase = 240f;
            }
            else if (id == "SIGNAL_BOOST")
            {
                pBase = playablePowerInHand ? 1280f : 720f;
            }
            else if (id == "ECHO_FORM")
            {
                pBase = facingLethal ? -200f : (totalEnemyHp >= 70 ? 1180f : 420f);
            }
            else if (id == "BUFFER")
            {
                pBase = 920f + (unblockedInc > 12 ? 320f : 0f);
            }
            else if (id == "DEFRAGMENT") pBase = 960f;
            else if (id == "CAPACITOR") pBase = 860f + (totalEnemyHp >= 90 ? 160f : 0f);
            else if (id == "LOOP") pBase = 840f;
            else if (id == "COOLANT") pBase = 820f;
            else if (id == "CONSUMING_SHADOW") pBase = 880f;
            else if (id == "HAILSTORM") pBase = 780f + (enemies.Length >= 2 ? 160f : 0f);
            else if (id == "ELECTRODYNAMICS") pBase = 840f + (enemies.Length >= 2 ? 220f : 0f);
            else if (id == "SPINNER") pBase = 800f;
            else if (id == "SUBROUTINE") pBase = 820f;
            else if (id == "THUNDER") pBase = 790f;
            else if (id == "STORM") pBase = 760f;
            else if (id == "CREATIVE_AI") pBase = (totalEnemyHp >= 110 && !facingLethal) ? 760f : 140f;
            else if (id == "SELF_REPAIR") pBase = 850f;
            else if (id == "BULK_UP") pBase = playerFocus >= 2 ? -220f : 420f;
            else pBase = 720f;

            if (hasAsleepBoss) pBase += 420f;
            else if (unblockedInc == 0 && totalEnemyHp >= 150) pBase += 240f;

            if (facingLethal && id != "BUFFER")
                pBase -= 900f;

            score += pBase;
        }

        // Artifact synergy before Biased Cognition
        if (id == "CORE_SURGE" && !playerArtifact && biasedInHand)
            score += 950f;

        // 2. Frost & Block (matching rust_sim/src/search.rs scale: Frost 700+, Block 520+)
        int frostCount = id == "GLACIER" ? 2 :
                         id == "CHILL" ? enemies.Length :
                         (IsFrostChannelCard(id) ? 1 : 0);
        int frostVal = Math.Max(0, 2 + Math.Max(0, playerFocus)) * frostCount;
        int totalDef = estBlock + frostVal;
        int dmgPrevented = Math.Min(totalDef, unblockedInc);

        if (frostCount > 0)
        {
            if (unblockedInc > 0)
            {
                float urg = facingLethal ? 34f : 24f;
                score += 700f + dmgPrevented * urg;
                if (facingLethal && (unblockedInc - dmgPrevented) < playerHp)
                    score += 700f;
            }
            else
            {
                score += 440f + frostVal * 18f + (allEnemiesIntangible ? 90f : 0f) + (hasAsleepBoss ? 180f : 0f);
            }
        }
        else if (estBlock > 0)
        {
            if (unblockedInc > 0)
            {
                // If Buffer is active and a single hit still exceeds estBlock, partial block saves 0 HP and still pops Buffer
                bool wastedUnderBuffer = playerBuffer > 0 && dmgPrevented < unblockedInc && enemies.Length == 1 &&
                                         card.Type == CardType.Skill && baseDmg == 0 && drawAmt == 0 &&
                                         id != "CHARGE_BATTERY" && id != "HOLOGRAM" && id != "COMPACT";
                if (wastedUnderBuffer)
                {
                    score -= 30f;
                }
                else
                {
                    float urg = facingLethal ? 38f : 24f;
                    score += 520f + dmgPrevented * urg;
                    if (facingLethal && (unblockedInc - dmgPrevented) < playerHp)
                        score += 700f;
                }
            }
            else if (playerRetainsBlock || id == "BLUR")
            {
                score += 180f + estBlock * 6f;
            }
            else if (card.Type == CardType.Skill && baseDmg == 0 && drawAmt == 0 && energyAmt == 0 &&
                     !IsOrbChannelCard(id) && !IsPlasmaChannelCard(id) && id != "CHARGE_BATTERY" &&
                     id != "HOLOGRAM" && id != "COMPACT")
            {
                // Pure block on 0 incoming damage -> strictly prefer EndTurn (cannot be overridden by azPolW!)
                witherGuarded = true;
                score -= 450f;
            }
            else
            {
                score += 35f;
            }
        }

        if (id == "COMPACT" && handStatusCount > 0)
            score += 480f + handStatusCount * 240f;

        // 3. Attacks, Lethal, Plow/Test-Subject Stun & Debuffs (matching search.rs scale: 250 + dmg*11)
        int netHpDmg = 0;
        bool killsTarget = false;
        bool killsAll = false;

        if (id == "GO_FOR_THE_EYES" || id == "BLIND" || id == "SHOCKWAVE")
        {
            if (targetIdx >= 0 && targetIdx < enemies.Length)
            {
                ref readonly var te = ref enemies[targetIdx];
                if (te.IncDmg > 0 && !te.Weak && !te.Artifact)
                    score += 420f + te.IncDmg * 10f;
            }
            else if (id == "SHOCKWAVE")
            {
                for (int i = 0; i < enemies.Length; i++)
                    if (enemies[i].IncDmg > 0 && !enemies[i].Weak && !enemies[i].Artifact)
                        score += 320f + enemies[i].IncDmg * 8f;
            }
        }
        if (id == "BEAM_CELL" || id == "TRIP" || id == "BULLSEYE" || id == "LOCK_ON")
        {
            if (targetIdx >= 0 && targetIdx < enemies.Length && !enemies[targetIdx].Artifact)
                score += 240f;
        }

        if (baseDmg > 0)
        {
            if (card.TargetType == TargetType.AllEnemies || card.TargetType == TargetType.RandomEnemy)
            {
                int totalDmg = 0;
                int aliveKilled = 0;
                for (int i = 0; i < enemies.Length; i++)
                {
                    if (enemies[i].Invincible) continue;
                    int d = EstimateDamageAgainst(baseDmg, hits, playerStr, playerWeak, enemies[i].Vulnerable, enemies[i].Intangible);
                    totalDmg += d;
                    int pastBlk = Math.Max(0, d - enemies[i].Block);
                    netHpDmg += Math.Min(pastBlk, enemies[i].Hp);
                    if (d >= enemies[i].EffHp) aliveKilled++;
                }
                killsTarget = aliveKilled > 0;
                killsAll = enemies.Length > 0 && aliveKilled == enemies.Length;

                if (enemies.Length == 0)
                {
                    if (drawAmt == 0 && estBlock == 0 && frostCount == 0 && !IsOrbChannelCard(id) && !IsPlasmaChannelCard(id))
                        score -= 120f;
                }
                else if (hasAsleepBoss && frostCount == 0 && estBlock == 0)
                    score -= 420f;
                else if (allEnemiesIntangible)
                    score += resolvedCost == 0 ? 35f : -120f;
                else
                    score += 250f + totalDmg * 11f + aliveKilled * 750f;
            }
            else if (targetIdx >= 0 && targetIdx < enemies.Length)
            {
                ref readonly var te = ref enemies[targetIdx];
                int d = EstimateDamageAgainst(baseDmg, hits, playerStr, playerWeak, te.Vulnerable, te.Intangible);
                netHpDmg = Math.Min(Math.Max(0, d - te.Block), te.Hp);
                killsTarget = !te.Invincible && d >= te.EffHp;
                killsAll = killsTarget && enemies.Length == 1 && te.Adaptable == 0;

                if (te.Invincible)
                {
                    if (frostCount == 0 && estBlock == 0 && drawAmt == 0)
                        score -= 500f;
                }
                else if (te.Asleep >= 2 && te.Hp > 40 && d > te.Block)
                {
                    // Do not wake sleeping Lagavulin Matriarch early over Powers/Frost setup
                    score -= 460f;
                }
                else if (te.Intangible && te.Hp > hits)
                {
                    score += resolvedCost == 0 ? 35f : 15f + d * 11f;
                }
                else
                {
                    float steamMult = maxSteamEruption > 0 ? 14f : 11f;
                    float steamBonus = maxSteamEruption >= 32 ? 220f : (maxSteamEruption >= 20 ? 145f : (maxSteamEruption > 0 ? 85f : 0f));
                    int effD = te.HardenedShell > 0 ? Math.Min(d, te.HardenedShell + te.Block) : d;
                    score += 250f + steamBonus + effD * steamMult;
                    if (id == "SUNDER")
                    {
                        score += 110f;
                        if (killsTarget) score += 380f; // Refunds 3 Energy on kill!
                    }
                    if (killsTarget)
                    {
                        if (te.Adaptable > 0 && te.MaxHp >= 90)
                            score += 3500f; // Test Subject phase transition stuns & wipes Enrage/Painful Stabs!
                        else
                            score += 750f + te.IncDmg * 16f;
                    }
                    else if (te.Plow > 0 && te.Hp > te.Plow && d >= (te.Hp + te.Block - te.Plow))
                    {
                        score += 3500f; // Ceremonial Beast Plow stun break!
                    }
                }

                if (te.Thorns > 0 && playerHp <= 20)
                    score -= te.Thorns * hits * 30f;

                // Kaiser Crab balanced arms check
                if (crabAliveCount >= 2 && te.CrabRage)
                {
                    if (te.Hp == maxCrabHp) score += 80f;
                    if (killsTarget && !facingLethal)
                    {
                        for (int j = 0; j < enemies.Length; j++)
                        {
                            if (j != targetIdx && enemies[j].CrabRage && enemies[j].Hp > 40)
                            {
                                score -= 550f;
                                break;
                            }
                        }
                    }
                }
            }

            if (killsAll)
                score += 5000f;
        }

        // 4. Offensive / Utility Orbs & Evoke (matching search.rs scale: 340..780!)
        if (IsPlasmaChannelCard(id))
        {
            score += 620f + (hasAsleepBoss ? 160f : 0f);
        }
        else if (id is "GLASSWORK" or "REFRACT")
        {
            score += 420f + Math.Max(0, playerFocus) * 25f;
        }
        else if (id == "RAINBOW")
        {
            // Channels Lightning + Frost + Dark (3 orbs in 1 card!)
            score += (hasAsleepBoss ? 220f : 520f) + Math.Max(0, playerFocus) * 45f;
        }
        else if (id is "ZAP" or "BALL_LIGHTNING" or "TEMPEST" or "LIGHTNING_ROD" or "VOLTAIC")
        {
            if (hasAsleepBoss && estBlock == 0)
                score -= 220f;
            else
                score += allEnemiesIntangible ? 40f : (360f + Math.Max(0, playerFocus) * 25f);
        }
        else if (id is "DARKNESS" or "NULL" or "SHADOW_SHIELD")
        {
            score += (allEnemiesIntangible ? 440f : 340f) + Math.Max(0, playerFocus) * 20f;
        }
        // Evoke cards (DUALCAST, MULTI_CAST, QUADCAST, RECURSION, FISSION, SHATTER)
        bool isEvokeCard = id is "DUALCAST" or "MULTI_CAST" or "QUADCAST" or "RECURSION";
        if (isEvokeCard && orbCount > 0 && frontOrbKind > 0)
        {
            int evTimes = id == "DUALCAST" ? 2 :
                          id == "QUADCAST" ? 4 :
                          id == "MULTI_CAST" ? Math.Max(1, currentEnergy + (card.IsUpgraded ? 1 : 0)) : 1;
            float evVal = frontOrbKind switch
            {
                2 => unblockedInc > 0 ? (680f + frontOrbEvoke * 20f) : 220f, // Frost
                4 => 780f,                                                    // Plasma
                3 => (allEnemiesIntangible || enemies.Length == 0) ? -260f : (480f + frontOrbEvoke * 18f), // Dark
                1 => (allEnemiesIntangible || enemies.Length == 0) ? -260f : (380f + frontOrbEvoke * 14f), // Lightning
                5 => (allEnemiesIntangible || enemies.Length == 0) ? -260f : (460f + frontOrbEvoke * 16f), // Glass
                _ => 0f,
            };
            float mult = evVal > 0f ? (1f + 0.65f * (Math.Min(evTimes, 6) - 1)) : 1f;
            score += evVal * mult;
        }
        else if (id == "FISSION" && orbCount > 0)
        {
            score += 360f + orbCount * 140f;
        }

        // Draw & Energy cards
        if (drawAmt > 0)
            score += 340f + drawAmt * 45f + (currentEnergy >= 2 ? 120f : 0f);
        else if (id == "COMPILE_DRIVER")
            score += 220f + Math.Min(orbCount, 3) * 55f;

        if (id == "CHARGE_BATTERY")
            score += 220f; // +1 Energy next turn
        else if (id is "SUPERCRITICAL" or "DOUBLE_ENERGY" or "TURBO" or "AGGREGATE" or "FUEL" or "ADRENALINE" or "ENERGY_SURGE" or "SCAVENGE")
        {
            if (energyUseful || id == "ADRENALINE")
                score += 420f + Math.Max(1, energyAmt) * 110f;
            else if (id is "TURBO" or "SUPERCRITICAL" or "DOUBLE_ENERGY")
                score -= 220f; // Never burn Exhaust energy / add Void when no card in hand needs extra energy!
            else
                score += 60f;
        }
        else if (energyAmt > 0)
        {
            score += energyUseful ? (340f + energyAmt * 90f) : 60f;
        }

        if (id is "SEEK" or "HOLOGRAM" or "WHITE_NOISE" or "APOTHEOSIS" or "MODDED")
            score += 520f;

        // 5. Enrage & Infested Prism VitalSpark (tainted_on_skill) caution
        if (anyEnrage && card.Type == CardType.Skill && id != "MODDED")
        {
            if (id == "HOLOGRAM" && !facingLethal)
                score -= 650f;
            else if (unblockedInc <= 0)
                score -= drawAmt > 0 ? 320f : 520f;
            else if (!facingLethal && estBlock < maxEnrage * 2 && frostCount == 0)
                score -= 220f + maxEnrage * 55f;
        }
        if (totalTaintedOnSkill > 0 && totalIncHits > 0 && card.Type == CardType.Skill)
        {
            int addedDmg = totalTaintedOnSkill * totalIncHits;
            if (playerVuln) addedDmg = (addedDmg * 3) / 2;
            int skillBlkGain = estBlock + frostVal;
            int eotUnblockedAfter = Math.Max(0, unblockedInc + addedDmg - skillBlkGain);
            int netExtraLoss = Math.Max(0, eotUnblockedAfter - unblockedInc);
            if (eotUnblockedAfter >= playerHp && !facingLethal && !killsAll && score < 2500f)
            {
                score = -5000f;
                witherGuarded = true;
            }
            else if (netExtraLoss > 0)
                score -= (unblockedInc > 0 && skillBlkGain > 0 ? 520f + Math.Min(skillBlkGain, unblockedInc) * 24f : 0f) + netExtraLoss * 40f;
            else if (skillBlkGain < addedDmg)
                score -= (addedDmg - skillBlkGain) * 22f;
        }

        // 5b. Echo Form priority & Queen Bound-duplicate guard
        if (echoReady)
        {
            if (id == "STRIKE_DEFECT" || id == "DEFEND_DEFECT")
                score -= 260f;
            else if (resolvedCost >= 2 || card.Type == CardType.Power || frostCount > 0)
                score += 260f;
        }
        if (hasUnboundDup)
            score -= 600f;
        // 6. Test Subject / Nemesis Intangible charged Dark orb evoke guard
        if ((allEnemiesIntangible || enemies.Length == 0) && frontIsChargedDark)
        {
            bool evokesFront = isEvokeCard ||
                               (orbsFull && (IsOrbChannelCard(id) || IsFrostChannelCard(id) || IsPlasmaChannelCard(id)));
            if (evokesFront)
                score -= 450f;
        }

        // 7. Debuff into Artifact guard
        if (IsDebuffCard(id) && targetIdx >= 0 && targetIdx < enemies.Length && enemies[targetIdx].Artifact)
            score -= witheringAtOne ? 650f : 350f;

        // 8. Zero-cost free positive-value bonus
        if (resolvedCost == 0 && score > 0f)
            score += 45f;

        // 9. Aeonglass WitheringPresence == 1 stop guard
        if (witheringAtOne && !killsAll)
        {
            bool savesLife = facingLethal && (dmgPrevented > 0 || killsTarget);
            bool worthwhileDef = dmgPrevented >= 10 && !(playerBuffer > 0 && unblockedInc >= 20);
            bool worthwhileDmg = netHpDmg >= 16 || killsTarget;
            bool worthwhilePower = card.Type == CardType.Power && !facingLethal;
            bool worthwhilePlasma = IsPlasmaChannelCard(id);

            if (!savesLife && !worthwhileDef && !worthwhileDmg && !worthwhilePower && !worthwhilePlasma)
            {
                score -= 850f;
                witherGuarded = true;
            }
            else if (playerBuffer > 0 && unblockedInc >= 20 && !savesLife)
            {
                // Do not pop Buffer on a Wither tick right before Aeonglass hits for 20+
                score -= 850f;
                witherGuarded = true;
            }
        }

        return score;
    }

    // ─── Exact Terminal & Horizon Scoring (matches search.rs) ───

    private static float ComputeRichMaxBonus(float richAzW, float richHpW, float richRunW)
    {
        // Exact additive shift `S` that lifts RichAzNet from centered `[-S, +S]` to strictly non-negative `[0, 2*S]`.
        // Shifting ScoreVictory by the EXACT same `+S` preserves rust_sim's exact Victory-vs-Ongoing HP/potion
        // tradeoff while lifting every surviving Ongoing state strictly above ScoreDefeat!
        if (_richAzNet == null) return 0f;
        if (richAzW <= 0f && richHpW <= 0f && richRunW <= 0f) return 0f;
        return 0.5f * Math.Max(0f, richAzW) + 2.0f * Math.Max(0f, richHpW) + 0.5f * Math.Max(0f, richRunW);
    }

    private static bool HasWaterfallGiantAlive(CombatState? cs)
    {
        if (cs?.Enemies == null) return false;
        foreach (var e in cs.Enemies)
        {
            if (e == null || !e.IsAlive) continue;
            if (e.CurrentHp >= 999999 || e.MaxHp >= 999999) return true;
            if (e.Powers == null) continue;
            foreach (var pw in e.Powers)
            {
                if (pw == null) continue;
                var pe = pw.Id.Entry.ToUpperInvariant();
                if (pe.Contains("STEAM_ERUPTION") || pe.Contains("ABOUT_TO_BLOW"))
                    return true;
            }
        }
        return false;
    }

    private static float GetEnemyHpWeight(int roomType, int bossId, bool hasWgAlive)
    {
        if (roomType >= 2)
            return hasWgAlive ? 20f : (bossId == 10 || bossId == 12 ? 15.5f : 12f);
        return 11f;
    }

    private static float ScoreVictory(int hp, int turnsTaken, int roomType, float richMaxBonus)
    {
        bool isBoss = roomType >= 2;
        float baseScore = isBoss
            ? 3200f + 95f * hp - 25f * turnsTaken
            : 1800f + 135f * hp - 25f * turnsTaken;
        return baseScore + richMaxBonus;
    }

    private static float ScoreDefeat(int turnsTaken, int horizon, int roomType, int bossId, CombatState? cs, int weightedEhp, int initWeightedEhp, Player player)
    {
        int turnsShort = Math.Max(0, (horizon + 2) - turnsTaken);
        bool isBoss = roomType >= 2;
        if (turnsTaken <= 1)
        {
            float pctRemoved = initWeightedEhp > 0
                ? Math.Max(0, initWeightedEhp - weightedEhp) * 100f / initWeightedEhp
                : 0f;
            return -50000f + 50f * pctRemoved;
        }

        float remW = GetEnemyHpWeight(roomType, bossId, HasWaterfallGiantAlive(cs));
        if (isBoss)
        {
            int focus = 0, echoForm = 0, creativeAi = 0, loopStacks = 0, coolant = 0;
            if (player.Creature?.Powers != null)
            {
                foreach (var pw in player.Creature.Powers)
                {
                    if (pw == null) continue;
                    var pe = pw.Id.Entry.ToUpperInvariant();
                    if (pe == "FOCUS_POWER") focus += pw.Amount;
                    else if (pe.Contains("ECHO_FORM")) echoForm += pw.Amount;
                    else if (pe == "CREATIVE_AI_POWER") creativeAi += pw.Amount;
                    else if (pe == "LOOP_POWER") loopStacks += pw.Amount;
                    else if (pe == "COOLANT_POWER") coolant += pw.Amount;
                }
            }
            float scaleTb = Math.Min(700f,
                180f * echoForm + 140f * creativeAi + 90f * Math.Max(0, focus)
                + 60f * loopStacks + 55f * coolant);
            return -2400f - 190f * turnsShort - remW * weightedEhp + scaleTb;
        }
        return -1400f - 180f * turnsShort - remW * weightedEhp;
    }

    private static float ScoreOngoingHorizon(
        CombatState? combatState,
        Player player,
        int act,
        int floor,
        int roomType,
        int bossId,
        float richAzW,
        float richHpW,
        float richRunW)
    {
        int hp = Math.Max(0, player.Creature?.CurrentHp ?? 0);
        int remEhp = SumWeightedEnemyHp(combatState);
        int orbSlots = player.PlayerCombatState?.OrbQueue?.Capacity ?? 0;
        bool isBoss = roomType >= 2;

        int focus = 0, echoForm = 0, buffer = 0, loopStacks = 0, coolant = 0;
        int selfRepair = 0, machineLearning = 0, biasedCog = 0, sandpit = 0, creativeAi = 0, thunder = 0;
        if (player.Creature?.Powers != null)
        {
            foreach (var pw in player.Creature.Powers)
            {
                if (pw == null) continue;
                var pe = pw.Id.Entry.ToUpperInvariant();
                if (pe == "FOCUS_POWER") focus += pw.Amount;
                else if (pe.Contains("ECHO_FORM")) echoForm += pw.Amount;
                else if (pe == "BUFFER_POWER") buffer += pw.Amount;
                else if (pe == "LOOP_POWER") loopStacks += pw.Amount;
                else if (pe == "COOLANT_POWER") coolant += pw.Amount;
                else if (pe == "SELF_REPAIR_POWER") selfRepair += pw.Amount;
                else if (pe == "MACHINE_LEARNING_POWER") machineLearning += pw.Amount;
                else if (pe == "CREATIVE_AI_POWER") creativeAi += pw.Amount;
                else if (pe == "THUNDER_POWER") thunder += pw.Amount;
                else if (pe == "BIASED_COGNITION_POWER" || pe == "BIAS_POWER") biasedCog += pw.Amount;
                else if (pe.Contains("SANDPIT") && pw.Amount > 0)
                    sandpit = (sandpit == 0) ? pw.Amount : Math.Min(sandpit, pw.Amount);
            }
        }

        // Check enemy-side boss mechanics (Waterfall Giant SteamEruption, The Insatiable Sandpit)
        bool hasWgAlive = false;
        int maxWgSteam = 0;
        if (combatState?.Enemies != null)
        {
            foreach (var e in combatState.Enemies)
            {
                if (e == null || !e.IsAlive) continue;
                if (e.CurrentHp >= 999999 || e.MaxHp >= 999999)
                    hasWgAlive = true;
                if (e.Powers == null) continue;
                foreach (var pw in e.Powers)
                {
                    if (pw == null) continue;
                    var pe = pw.Id.Entry.ToUpperInvariant();
                    if (pe.Contains("STEAM_ERUPTION") || pe.Contains("ABOUT_TO_BLOW"))
                    {
                        hasWgAlive = true;
                        if (pe.Contains("STEAM_ERUPTION"))
                            maxWgSteam = Math.Max(maxWgSteam, pw.Amount);
                    }
                    else if (pe.Contains("SANDPIT") && pw.Amount > 0)
                    {
                        sandpit = (sandpit == 0) ? pw.Amount : Math.Min(sandpit, pw.Amount);
                    }
                }
            }
        }

        int frost = 0, plasma = 0, lightning = 0, glass = 0;
        float darkEvokeSum = 0f;
        var orbs = player.PlayerCombatState?.OrbQueue?.Orbs;
        if (orbs != null)
        {
            for (int i = 0; i < orbs.Count; i++)
            {
                var o = orbs[i];
                if (o == null) continue;
                var oname = o.GetType().Name;
                if (oname.Contains("Frost", StringComparison.OrdinalIgnoreCase)) frost++;
                else if (oname.Contains("Plasma", StringComparison.OrdinalIgnoreCase)) plasma++;
                else if (oname.Contains("Lightning", StringComparison.OrdinalIgnoreCase)) lightning++;
                else if (oname.Contains("Glass", StringComparison.OrdinalIgnoreCase)) glass++;
                else if (oname.Contains("Dark", StringComparison.OrdinalIgnoreCase)) darkEvokeSum += (float)o.EvokeVal;
            }
        }

        float focusPos = Math.Max(0, focus);
        float focusNeg = Math.Max(0, -focus);
        float score;
        float remW = GetEnemyHpWeight(roomType, bossId, hasWgAlive);
        float scalingBonus;
        float pen = 0f;
        if (isBoss)
        {
            scalingBonus = 85f * focusPos * (1f + frost)
                         + 45f * orbSlots
                         + 110f * echoForm
                         + 75f * creativeAi
                         + 75f * buffer
                         + 50f * loopStacks
                         + 45f * coolant
                         + 35f * thunder
                         + 22f * selfRepair
                         + 30f * machineLearning
                         + 28f * frost
                         + 30f * plasma
                         + 12f * lightning
                         + 16f * glass
                         + 0.55f * darkEvokeSum;
            scalingBonus = Math.Min(scalingBonus, 3600f);
            pen += 45f * focusNeg;
            if (hasWgAlive)
                pen += 45f * Math.Max(0, maxWgSteam - 20) + 90f * Math.Max(0, maxWgSteam - hp);
            if (sandpit == 1)
                pen += 550f;
            score = 95f * hp - remW * remEhp + scalingBonus;
        }
        else
        {
            scalingBonus = 65f * focusPos * (1f + frost)
                         + 35f * orbSlots
                         + 65f * echoForm
                         + 50f * buffer
                         + 35f * loopStacks
                         + 30f * coolant
                         + 24f * selfRepair
                         + 22f * machineLearning
                         + 20f * frost
                         + 22f * plasma
                         + 10f * lightning
                         + 12f * glass
                         + 0.45f * darkEvokeSum;
            scalingBonus = Math.Min(scalingBonus, 2200f);
            pen += 40f * focusNeg;
            if (sandpit == 1)
                pen += 400f;
            score = 105f * hp - remW * remEhp + scalingBonus;
        }

        if (biasedCog > 0)
        {
            if (remEhp > 140)
                pen += (350f + 1.5f * (remEhp - 140)) * biasedCog;
            else
                pen += 20f * biasedCog;
        }
        // Penalize status/curse bloat added to piles (e.g. Void from TURBO, Burn, Dazed, Wound)
        // and Insatiable Frantic Escape cost escalation (fe_tax)
        int junkCount = 0;
        float feTax = 0f;
        var pcs = player.PlayerCombatState;
        if (pcs != null)
        {
            void CountPileJunk(CardPile? pile)
            {
                var cards = pile?.Cards;
                if (cards == null) return;
                for (int i = 0; i < cards.Count; i++)
                {
                    var c = cards[i];
                    if (c == null) continue;
                    var cid = c.Id.Entry;
                    if ((bossId == 9 || sandpit > 0) && cid.Equals("FRANTIC_ESCAPE", StringComparison.OrdinalIgnoreCase))
                    {
                        int feCost = Math.Max(0, c.EnergyCost?.GetResolved() ?? 0);
                        if (feCost > 1)
                            feTax += (feCost - 1) * 45f;
                    }
                    if (c.Type == CardType.Status || (c.Type == CardType.Curse && !cid.Equals("ASCENDERS_BANE", StringComparison.OrdinalIgnoreCase)))
                        junkCount++;
                }
            }
            CountPileJunk(pcs.Hand);
            CountPileJunk(pcs.DrawPile);
            CountPileJunk(pcs.DiscardPile);
        }
        if (junkCount > 0)
            pen += (bossId == 10 ? 32f : (isBoss ? 24f : 20f)) * junkCount;
        if (feTax > 0f)
            pen += feTax;

        // Cap ongoing penalties so strict monotonicity ScoreDefeat < ScoreOngoingHorizon < ScoreVictory ALWAYS holds!
        score -= Math.Min(pen, isBoss ? 1400f : 1200f);

        if (bossId == 10 && isBoss)
        {
            // Aeonglass early safety bonus for Buffer/Frost stability
            if (hp >= 35 && (buffer > 0 || frost >= 2))
                score += 65f;
        }

        // Strictly NON-NEGATIVE RichAzNet contribution in [0, ComputeRichMaxBonus]
        var richNet = _richAzNet;
        if (richNet != null && combatState != null && (richAzW > 0f || richHpW > 0f || richRunW > 0f))
        {
            Span<float> feats736 = stackalloc float[CombatFeatureExtractor.RICH_DIM];
            CombatFeatureExtractor.ExtractRichCombat736(combatState, player, act, floor, roomType, bossId, feats736);
            var (pCw, hpDeltaScaled, pRw) = richNet.Eval(feats736);
            float pCwPos = Math.Clamp(pCw, 0f, 1f);
            float hpPos = Math.Clamp(hpDeltaScaled + 2.0f, 0f, 5.0f);
            float pRwPos = Math.Clamp(pRw, 0f, 1f);
            score += Math.Max(0f, richAzW) * pCwPos
                   + Math.Max(0f, richHpW) * hpPos
                   + Math.Max(0f, richRunW) * pRwPos;
        }

        return score;
    }

    private static int SumWeightedEnemyHp(CombatState? cs)
    {
        if (cs?.Enemies == null) return 0;
        int sum = 0;
        foreach (var e in cs.Enemies)
        {
            if (e == null) continue;
            int eff = CombatFeatureExtractor.ComputeEnemyEffectiveHp(e, out bool active, out _);
            if (!active || eff <= 0 || eff >= 999999) continue;
            bool isMinion = false;
            var mid = e.Monster?.Id?.Entry ?? "";
            if (mid.Contains("AMALGAM", StringComparison.OrdinalIgnoreCase))
                isMinion = true;
            else if (e.Powers != null)
            {
                foreach (var pw in e.Powers)
                {
                    if (pw != null && pw.Id.Entry.Equals("MINION_POWER", StringComparison.OrdinalIgnoreCase))
                    {
                        isMinion = true;
                        break;
                    }
                }
            }
            if (isMinion)
                sum += (int)MathF.Round(eff * (e.MaxHp > 120 ? 0.15f : 0.45f));
            else
                sum += eff;
        }
        return sum;
    }

    private static float ComputePotionConservationCost(
        CombatState combatState,
        Player player,
        int potionIndex,
        int act,
        int roomType,
        int potionsUsedThisCombat)
    {
        var potions = player.Potions?.ToList();
        if (potions == null || potionIndex < 0 || potionIndex >= potions.Count || potions[potionIndex] == null)
            return 2000f;

        var pot = potions[potionIndex];
        string pid = pot.Id.Entry.ToUpperInvariant();
        if (pid.Contains("FRUIT_JUICE") || pid.Contains("POTION_SHAPED_ROCK"))
            return 0f;

        string rarStr = pot.Rarity.ToString().ToUpperInvariant();
        float rarityMult = rarStr switch
        {
            "UNCOMMON" => 1.15f,
            "RARE" => 1.30f,
            "TOKEN" => 0.75f,
            _ => 1.0f,
        };

        bool isBossScalingPot =
            pid.Contains("FOCUS_POTION") || pid.Contains("POWER_POTION") ||
            pid.Contains("HEART_OF_IRON") || pid.Contains("POTION_OF_CAPACITY") ||
            pid.Contains("BLESSING_OF_THE_FORGE") || pid.Contains("REGEN_POTION") ||
            pid.Contains("DUPLICATOR") || pid.Contains("MAZALETH") ||
            pid.Contains("ESSENCE_OF_DARKNESS");

        int nonNullPotions = 0;
        int realPotions = 0;
        for (int i = 0; i < potions.Count; i++)
        {
            var p = potions[i];
            if (p == null) continue;
            nonNullPotions++;
            string e = p.Id.Entry.ToUpperInvariant();
            if (e.Contains("FAIRY_IN_A_BOTTLE") || e.Contains("POTION_SHAPED_ROCK"))
                continue;
            realPotions++;
        }
        int maxPotionSlots = Math.Max(1, player.MaxPotionCount);
        bool beltFull = nonNullPotions >= maxPotionSlots;

        int hp = player.Creature?.CurrentHp ?? 50;
        int maxHp = Math.Max(1, player.Creature?.MaxHp ?? 75);
        int block = player.Creature?.Block ?? 0;
        int passiveFrost = 0;
        var orbList = player.PlayerCombatState?.OrbQueue?.Orbs;
        if (orbList != null)
        {
            for (int oi = 0; oi < orbList.Count; oi++)
            {
                var o = orbList[oi];
                if (o != null && o.GetType().Name.Contains("Frost", StringComparison.OrdinalIgnoreCase))
                    passiveFrost += Math.Max(0, (int)o.PassiveVal);
            }
        }
        int inc = EstimateTotalIncomingDamage(combatState, player);
        int unblockedInc = Math.Max(0, inc - block - passiveFrost);
        float cost;
        if (roomType >= 2)
        {
            if (act >= 3)
            {
                if (pid.Contains("VULNERABLE_POTION"))
                {
                    bool hasValidVulnTarget = false;
                    if (combatState.Enemies != null)
                    {
                        foreach (var e in combatState.Enemies)
                        {
                            if (e == null || !e.IsAlive || e.CurrentHp <= 0) continue;
                            bool hasArt = false, hasAdapt = false, hasPainful = false;
                            if (e.Powers != null)
                            {
                                foreach (var pw in e.Powers)
                                {
                                    if (pw == null || pw.Amount <= 0) continue;
                                    var pe = pw.Id.Entry.ToUpperInvariant();
                                    if (pe == "ARTIFACT_POWER") hasArt = true;
                                    else if (pe.Contains("ADAPTABLE")) hasAdapt = true;
                                    else if (pe.Contains("PAINFUL_STABS")) hasPainful = true;
                                }
                            }
                            bool isTsP1 = hasAdapt && e.MaxHp >= 90 && e.MaxHp <= 130 && !hasPainful;
                            if (!isTsP1 && !hasArt) { hasValidVulnTarget = true; break; }
                        }
                    }
                    return hasValidVulnTarget ? 20f : 80f;
                }
                return 80f;
            }
            return 150f * (0.85f + 0.15f * rarityMult);
        }
        else if (roomType == 1)
        {
            float extraSpent = (act >= 3 && realPotions >= 2)
                ? potionsUsedThisCombat * 320f
                : potionsUsedThisCombat * 750f;

            if (act >= 3)
            {
                int aliveEnemies = 0;
                bool isMechaKnight = false;
                int knightLikeCnt = 0;
                bool mechaThreat = false;
                var playerCreatures = combatState.PlayerCreatures?.ToList();
                if (combatState.Enemies != null)
                {
                    foreach (var e in combatState.Enemies)
                    {
                        if (e == null || !e.IsAlive || e.CurrentHp <= 0) continue;
                        aliveEnemies++;
                        int eStr = 0;
                        bool hasAdapt = false, hasPlow = false, isMinion = false;
                        if (e.Powers != null)
                        {
                            foreach (var pw in e.Powers)
                            {
                                if (pw == null) continue;
                                var pe = pw.Id.Entry.ToUpperInvariant();
                                if (pe == "STRENGTH_POWER") eStr += pw.Amount;
                                else if (pe.Contains("ADAPTABLE")) hasAdapt = true;
                                else if (pe.Contains("PLOW")) hasPlow = true;
                                else if (pe == "MINION_POWER") isMinion = true;
                            }
                        }
                        if (e.MaxHp >= 290 && e.MaxHp <= 345 && !isMinion && !hasAdapt && !hasPlow)
                        {
                            isMechaKnight = true;
                            int eInc = GetEnemyIncomingDamage(e, playerCreatures);
                            if (eInc >= 35 || eStr >= 3) mechaThreat = true;
                        }
                        if (e.MaxHp >= 75 && e.MaxHp <= 145 && !isMinion)
                            knightLikeCnt++;
                    }
                }
                bool hasHexOrDampen = false;
                if (player.Creature?.Powers != null)
                {
                    foreach (var pw in player.Creature.Powers)
                    {
                        if (pw == null || pw.Amount <= 0) continue;
                        var pe = pw.Id.Entry.ToUpperInvariant();
                        if (pe.Contains("HEX") || pe.Contains("DAMPEN")) hasHexOrDampen = true;
                    }
                }
                bool isDeadlyA3Elite = isMechaKnight || (aliveEnemies >= 2 && knightLikeCnt >= 2) || hasHexOrDampen;
                bool a3eEndangered = hp <= 34 || (hp - unblockedInc) <= 16 ||
                    (isDeadlyA3Elite && (hp <= 52 || (hp - unblockedInc) <= 24 || mechaThreat));
                bool healthyLastPot = realPotions <= 1 && (hp - unblockedInc) >= 14 && hp > 24 && !mechaThreat;

                float baseCost = realPotions <= 1
                    ? (healthyLastPot ? 2400f * rarityMult : 950f * rarityMult)
                    : (realPotions >= 3 ? 260f * rarityMult : (realPotions >= 2 || beltFull ? 360f * rarityMult : 1250f * rarityMult));

                if (isBossScalingPot && healthyLastPot)
                {
                    baseCost *= 2.0f;
                    if (pid.Contains("REGEN_POTION") && hp * 100 >= maxHp * 65)
                        baseCost += 1200f;
                }
                else if (isBossScalingPot && realPotions >= 2 && !a3eEndangered && !isDeadlyA3Elite)
                {
                    baseCost *= 1.35f;
                    if (pid.Contains("REGEN_POTION") && hp * 100 >= maxHp * 65)
                        baseCost += 800f;
                }
                else if (pid.Contains("REGEN_POTION") && !a3eEndangered && hp * 100 >= maxHp * 65)
                {
                    baseCost += 800f;
                }
                cost = baseCost + extraSpent;
            }
            else
            {
                // Act 1-2 Elite: strictly preserve potions for Act 1/2 Boss!
                float baseCost = beltFull ? 1150f * rarityMult : 2000f * rarityMult;
                cost = baseCost + extraSpent;
            }
        }
        else
        {
            // Normal Monster: strongly preserve potions unless survival emergency
            cost = 2400f * rarityMult;
        }

        // Emergency survival discount for Monster / Elite
        if (roomType <= 1)
        {
            if (roomType == 1 && act >= 3 && realPotions <= 1)
            {
                if ((hp - unblockedInc) <= 10 || hp <= 20)
                    cost *= 0.25f;
                else if ((hp - unblockedInc) <= 13 || hp <= 26)
                    cost *= 0.45f;
            }
            else if (roomType == 1 && act >= 3 && (hp <= 36 || (hp - unblockedInc) <= 18))
            {
                cost *= 0.35f;
            }
            else if (hp <= 22 || (hp - unblockedInc) <= (roomType == 1 && act < 3 ? 6 : 12))
            {
                cost *= 0.42f;
            }
            else if (hp <= 34 && !(roomType == 1 && act >= 3 && isBossScalingPot && realPotions <= 1))
            {
                cost *= 0.72f;
            }
        }

        return cost;
    }

    // ─── Small Combat Inspection Helpers ───

    private static List<Creature> GetAliveEnemies(CombatState? cs)
    {
        var list = new List<Creature>(4);
        if (cs?.Enemies == null) return list;
        foreach (var e in cs.Enemies)
        {
            if (e != null && e.IsAlive)
                list.Add(e);
        }
        return list;
    }

    private static bool AllEnemiesDead(CombatState? cs)
    {
        if (cs?.Enemies == null) return true;
        foreach (var e in cs.Enemies)
        {
            if (e == null) continue;
            CombatFeatureExtractor.ComputeEnemyEffectiveHp(e, out bool active, out _);
            if (active)
                return false;
        }
        return true;
    }

    private static bool HasAboutToBlowEnemy(CombatState? cs)
    {
        if (cs?.Enemies == null) return false;
        foreach (var e in cs.Enemies)
        {
            if (e == null || !e.IsAlive) continue;
            if (e.CurrentHp >= 999999 || e.MaxHp >= 999999) return true;
            if (e.Powers != null)
            {
                foreach (var pw in e.Powers)
                {
                    if (pw != null && pw.Id.Entry.Contains("ABOUT_TO_BLOW", StringComparison.OrdinalIgnoreCase))
                        return true;
                }
            }
        }
        return false;
    }

    private static int GetMaxSteamEruption(CombatState? cs, out bool anyAboutToBlow)
    {
        anyAboutToBlow = false;
        int maxSe = 0;
        if (cs?.Enemies == null) return 0;
        foreach (var e in cs.Enemies)
        {
            if (e == null || !e.IsAlive) continue;
            if (e.CurrentHp >= 999999 || e.MaxHp >= 999999) anyAboutToBlow = true;
            if (e.Powers == null) continue;
            foreach (var pw in e.Powers)
            {
                if (pw == null) continue;
                var pe = pw.Id.Entry.ToUpperInvariant();
                if (pe.Contains("ABOUT_TO_BLOW")) anyAboutToBlow = true;
                else if (pe.Contains("STEAM_ERUPTION")) maxSe = Math.Max(maxSe, pw.Amount);
            }
        }
        return maxSe;
    }

    private static int GetMaxAsleepBoss(CombatState? cs)
    {
        int maxAsleep = 0;
        if (cs?.Enemies == null) return 0;
        foreach (var e in cs.Enemies)
        {
            if (e == null || !e.IsAlive || e.CurrentHp <= 40 || e.Powers == null) continue;
            foreach (var pw in e.Powers)
            {
                if (pw == null) continue;
                var pe = pw.Id.Entry.ToUpperInvariant();
                if (pe.Contains("ASLEEP") || pe.Contains("SLUMBER"))
                    maxAsleep = Math.Max(maxAsleep, pw.Amount);
            }
        }
        return maxAsleep;
    }

    private float TryUseRolloutPotion(
        Player player,
        CombatState cs,
        int act,
        int roomType,
        int rolloutTurn,
        int curPotsUsed,
        ref bool rolloutPotUsed)
    {
        if (rolloutPotUsed) return 0f;
        var potions = player.Potions?.ToList();
        if (potions == null || potions.Count == 0) return 0f;

        int remEhp = SumWeightedEnemyHp(cs);
        if (remEhp <= 22) return 0f;

        int hp = player.Creature?.CurrentHp ?? 50;
        int block = player.Creature?.Block ?? 0;
        int passiveFrost = 0;
        var orbList = player.PlayerCombatState?.OrbQueue?.Orbs;
        if (orbList != null)
        {
            for (int oi = 0; oi < orbList.Count; oi++)
            {
                var o = orbList[oi];
                if (o != null && o.GetType().Name.Contains("Frost", StringComparison.OrdinalIgnoreCase))
                    passiveFrost += Math.Max(0, (int)o.PassiveVal);
            }
        }
        int inc = EstimateTotalIncomingDamage(cs, player);
        int unblockedInc = Math.Max(0, inc - block - passiveFrost);
        bool facingLethal = unblockedInc >= hp;
        bool desperate = (roomType == 1 && act < 3)
            ? facingLethal
            : (facingLethal || (hp <= 22 && remEhp >= 35));
        bool earlyBossScale = rolloutTurn <= 1 && roomType >= 2 && remEhp >= 60;
        if (!desperate && !earlyBossScale) return 0f;

        var alive = GetAliveEnemies(cs);
        for (int pi = 0; pi < potions.Count; pi++)
        {
            var pot = potions[pi];
            if (pot == null) continue;
            string pid = pot.Id.Entry.ToUpperInvariant();
            if (pid.Contains("FAIRY_IN_A_BOTTLE") || pid.Contains("EMPTY") || pid.Contains("POTION_SLOT"))
                continue;

            bool isScale =
                pid.Contains("FOCUS_POTION") || pid.Contains("POTION_OF_CAPACITY") ||
                pid.Contains("DEXTERITY_POTION") || pid.Contains("POWER_POTION") ||
                pid.Contains("ESSENCE_OF_DARKNESS") || pid.Contains("HEART_OF_IRON") ||
                pid.Contains("MAZALETH") || pid.Contains("LIQUID_BRONZE") ||
                pid.Contains("BLESSING_OF_THE_FORGE") || pid.Contains("DUPLICATOR") ||
                pid.Contains("REGEN_POTION") || pid.Contains("STRENGTH_POTION") ||
                pid.Contains("SKILL_POTION") || pid.Contains("ATTACK_POTION");

            bool isSave =
                pid.Contains("BLOCK_POTION") || pid.Contains("ENERGY_POTION") ||
                pid.Contains("FORTIFIER") || pid.Contains("SHIP_IN_A_BOTTLE") ||
                pid.Contains("SHACKLING_POTION") || pid.Contains("SWIFT_POTION") ||
                pid.Contains("SPEED_POTION") || pid.Contains("FIRE_POTION") ||
                pid.Contains("POTION_SHAPED_ROCK") || pid.Contains("EXPLOSIVE") ||
                pid.Contains("WEAK_POTION") || pid.Contains("VULNERABLE_POTION") ||
                pid.Contains("FEAR_POTION") || pid.Contains("FLEX_POTION") ||
                pid.Contains("CLARITY_EXTRACT") || pid.Contains("BEETLE_JUICE");

            bool allowScaleInDesperate = isScale && !(roomType == 1 && remEhp < 50 && !pid.Contains("SKILL_POTION") && !pid.Contains("ATTACK_POTION") && !pid.Contains("DEXTERITY_POTION"));
            if (!((earlyBossScale && isScale) || (desperate && (isSave || allowScaleInDesperate))))
                continue;
            int targetIdx = -1;
            if (pot.TargetType == TargetType.AnyEnemy)
            {
                if (alive.Count == 0) continue;
                targetIdx = 0;
                int bestHp = int.MinValue;
                for (int ei = 0; ei < alive.Count; ei++)
                {
                    if (alive[ei].CurrentHp < 999999 && alive[ei].CurrentHp > bestHp)
                    {
                        bestHp = alive[ei].CurrentHp;
                        targetIdx = ei;
                    }
                }
            }

            float cost = ComputePotionConservationCost(cs, player, pi, act, roomType, curPotsUsed);
            if (FastUsePotion(player, pi, targetIdx))
            {
                rolloutPotUsed = true;
                return cost;
            }
        }
        return 0f;
    }

    private static bool IsPlayerDefeated(Player player) =>
        player.Creature == null || player.Creature.IsDead;

    private static bool IsCombatVictory(Player player, CombatState? cs) =>
        !IsPlayerDefeated(player) && (!CombatManager.Instance.IsInProgress || AllEnemiesDead(cs));
    private static int SumAliveEnemyHp(CombatState? cs)
    {
        if (cs?.Enemies == null) return 0;
        int sum = 0;
        foreach (var e in cs.Enemies)
        {
            if (e != null && e.IsAlive && e.CurrentHp > 0 && e.CurrentHp < 999999)
                sum += e.CurrentHp;
        }
        return sum;
    }

    private static int GetFocusAmount(Creature? creature)
    {
        if (creature?.Powers == null) return 0;
        int focus = 0;
        foreach (var pw in creature.Powers)
        {
            if (pw is FocusPower)
                focus += pw.Amount;
        }
        return focus;
    }

    private static int GetEnemyIncomingDamageAndHits(Creature enemy, List<Creature>? playerCreatures, out int hits)
    {
        int total = 0;
        hits = 0;
        try
        {
            var intents = enemy.Monster?.NextMove?.Intents;
            if (intents == null || playerCreatures == null) return 0;
            foreach (var intent in intents)
            {
                if (intent is AttackIntent atk)
                {
                    int d = Math.Max(0, atk.GetTotalDamage(playerCreatures, enemy));
                    if (d > 0)
                    {
                        total += d;
                        hits += Math.Max(1, atk.Repeats);
                    }
                }
            }
        }
        catch { }
        return total;
    }

    private static int GetEnemyIncomingDamage(Creature enemy, List<Creature>? playerCreatures)
    {
        int total = 0;
        try
        {
            var intents = enemy.Monster?.NextMove?.Intents;
            if (intents == null || playerCreatures == null) return 0;
            foreach (var intent in intents)
            {
                if (intent is AttackIntent atk)
                    total += Math.Max(0, atk.GetTotalDamage(playerCreatures, enemy));
            }
        }
        catch { }
        return total;
    }

    private static int EstimateTotalIncomingDamage(CombatState? cs, Player player)
    {
        if (cs?.Enemies == null) return 0;
        var playerCreatures = cs.PlayerCreatures?.ToList();
        int total = 0;
        foreach (var e in cs.Enemies)
        {
            if (e != null && e.IsAlive)
                total += GetEnemyIncomingDamage(e, playerCreatures);
        }
        return total;
    }

    private static int EstimateDamageAgainst(
        int baseDmg, int hits, int playerStr, bool playerWeak, bool targetVuln, bool targetIntangible)
    {
        if (baseDmg <= 0) return 0;
        int h = Math.Max(1, hits);
        if (targetIntangible) return h;
        float perHit = Math.Max(0, baseDmg + playerStr);
        if (playerWeak) perHit *= 0.75f;
        if (targetVuln) perHit *= 1.5f;
        return Math.Max(0, (int)MathF.Floor(perHit)) * h;
    }

    private static void ReadCardQuickStats(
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
                if (name.Equals("Damage", StringComparison.OrdinalIgnoreCase))
                    baseDmg = Math.Max(baseDmg, (int)dv.BaseValue);
                else if (name.Equals("CalculatedDamage", StringComparison.OrdinalIgnoreCase))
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

    private static bool IsCoreScalingPower(string id) => id is
        "ECHO_FORM" or "DEFRAGMENT" or "BIASED_COGNITION" or "CAPACITOR" or
        "CREATIVE_AI" or "LOOP" or "BUFFER" or "COOLANT" or "ELECTRODYNAMICS" or
        "MACHINE_LEARNING" or "SELF_REPAIR" or "HEATSINKS" or "STATIC_DISCHARGE" or
        "STORM" or "THUNDER" or "CONSUMED" or "CONSUME";

    private static bool IsHighValueUtilityCard(string id) => id is
        "GLACIER" or "COOLHEADED" or "SEEK" or "HOLOGRAM" or "TURBO" or
        "AGGREGATE" or "SKIM" or "COMPILE_DRIVER" or "REINFORCED_BODY" or
        "GENETIC_ALGORITHM" or "CHARGE_BATTERY" or "DUALCAST" or "FISSION" or
        "COLD_SNAP" or "BALL_LIGHTNING" or "DOOM_AND_GLOOM" or "CORE_SURGE";

    private static bool IsFrostChannelCard(string id) => id is
        "GLACIER" or "COOLHEADED" or "COLD_SNAP" or "CHILL" or "BLIZZARD" or "RAINBOW";

    private static bool IsPlasmaChannelCard(string id) => id is
        "FUSION" or "METEOR_STRIKE" or "CHAOS";

    private static bool IsOrbChannelCard(string id) => id is
        "ZAP" or "BALL_LIGHTNING" or "ELECTRODYNAMICS" or "TEMPEST" or
        "DARKNESS" or "DOOM_AND_GLOOM" or "RAINBOW" or "CHAOS" or "GLASS_ORB" or "CAPACITOR";

    private static bool IsDebuffCard(string id) => id is
        "BEAM_CELL" or "GO_FOR_THE_EYES" or "LOCK_ON" or "BULLSEYE" or
        "BLIND" or "TRIP" or "DARK_SHACKLES" or "MELTER";
}
