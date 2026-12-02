using System.Buffers;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Runtime.Loader;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace Sts2Headless;

class Program
{
    private static readonly JsonSerializerOptions JsonOpts = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
        WriteIndented = false,
    };

    [DllImport("winmm.dll", EntryPoint = "timeBeginPeriod")]
    private static extern uint TimeBeginPeriod(uint uMilliseconds);

    [DllImport("winmm.dll", EntryPoint = "timeEndPeriod")]
    private static extern uint TimeEndPeriod(uint uMilliseconds);

    /// <summary>
    /// Locate the directory containing sts2.dll: STS2_LIB env, walk up from BaseDirectory, then BaseDirectory/lib.
    /// </summary>
    private static string ResolveLibDirectory()
    {
        var envLib = Environment.GetEnvironmentVariable("STS2_LIB");
        if (!string.IsNullOrWhiteSpace(envLib))
        {
            var p = Path.GetFullPath(envLib.Trim());
            if (Directory.Exists(p) && File.Exists(Path.Combine(p, "sts2.dll")))
                return p;
        }

        var dir = AppContext.BaseDirectory;
        for (var depth = 0; depth < 16 && !string.IsNullOrEmpty(dir); depth++)
        {
            var candidate = Path.Combine(dir, "lib");
            if (Directory.Exists(candidate) && File.Exists(Path.Combine(candidate, "sts2.dll")))
                return Path.GetFullPath(candidate);
            dir = Directory.GetParent(dir)?.FullName ?? "";
        }

        return Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "lib"));
    }

    static void Main(string[] args)
    {
        bool timerBoosted = false;
        if (OperatingSystem.IsWindows())
        {
            try { timerBoosted = TimeBeginPeriod(1) == 0; }
            catch { }
        }
        try
        {
        RunMainLoop();
        }
        finally
        {
            if (timerBoosted)
            {
                try { TimeEndPeriod(1); }
                catch { }
            }
        }
    }

    static void RunMainLoop()
    {
        // Prevent unhandled exceptions from crashing the process
        AppDomain.CurrentDomain.UnhandledException += (_, e) =>
        {
            Console.Error.WriteLine($"[FATAL] Unhandled: {e.ExceptionObject}");
        };
        TaskScheduler.UnobservedTaskException += (_, e) =>
        {
            Console.Error.WriteLine($"[WARN] Unobserved task exception: {e.Exception}");
            e.SetObserved();
        };

        var libDir = ResolveLibDirectory();

        AssemblyLoadContext.Default.Resolving += (ctx, name) =>
        {
            var path = Path.Combine(libDir, name.Name + ".dll");
            if (File.Exists(path))
                return ctx.LoadFromAssemblyPath(Path.GetFullPath(path));

            // Also check game directory (via STS2_GAME_DIR env var)
            var gameDir = Environment.GetEnvironmentVariable("STS2_GAME_DIR") ?? "";
            if (!string.IsNullOrEmpty(gameDir))
            {
                path = Path.Combine(gameDir, name.Name + ".dll");
                if (File.Exists(path))
                    return ctx.LoadFromAssemblyPath(path);
            }

            return null;
        };

        var sim = new RunSimulator();
        WriteLine(new Dictionary<string, object?> { ["type"] = "ready", ["version"] = "0.2.0" });

        using var reader = new StreamReader(Console.OpenStandardInput(), Encoding.UTF8, detectEncodingFromByteOrderMarks: false, bufferSize: 4096);
        string? line;
        while ((line = reader.ReadLine()) != null)
        {
            line = line.Trim();
            if (string.IsNullOrEmpty(line)) continue;
            Dictionary<string, object?>? result;
            try
            {
                var cmd = JsonSerializer.Deserialize<JsonElement>(line);
                result = HandleCommand(sim, cmd);
            }
            catch (JsonException ex)
            {
                result = new Dictionary<string, object?> { ["type"] = "error", ["message"] = $"Invalid JSON: {ex.Message}" };
            }
            catch (Exception ex)
            {
                result = new Dictionary<string, object?> { ["type"] = "error", ["message"] = $"{ex.GetType().Name}: {ex.Message}", ["stack_trace"] = ex.ToString() };
            }

            if (result != null)
            {
                WriteLine(result);
                if (result.TryGetValue("type", out var resultTypeObj) &&
                    string.Equals(resultTypeObj as string, "quit_result", StringComparison.Ordinal))
                {
                    break;
                }
            }
        }
    }

    static Dictionary<string, object?>? HandleCommand(RunSimulator sim, JsonElement cmd)
    {
        var cmdType = cmd.GetProperty("cmd").GetString() ?? "";
        switch (cmdType)
        {
            case "start_run":
                return sim.StartRun(
                    cmd.TryGetProperty("character", out var ch) ? ch.GetString() ?? "Ironclad" : "Ironclad",
                    cmd.TryGetProperty("ascension", out var asc) ? asc.GetInt32() : 0,
                    cmd.TryGetProperty("seed", out var s) ? s.GetString() : null,
                    cmd.TryGetProperty("lang", out var lang) ? lang.GetString() ?? "en" : "en",
                    cmd.TryGetProperty("game_mode", out var gm) ? gm.GetString() ?? "Standard" : "Standard",
                    cmd.TryGetProperty("fast_mode", out var fm) && fm.ValueKind == JsonValueKind.True,
                    cmd.TryGetProperty("act1", out var act1Prop) && act1Prop.ValueKind == JsonValueKind.String ? act1Prop.GetString() : null
                );

            case "action":
            {
                var action = cmd.GetProperty("action").GetString() ?? "";
                Dictionary<string, object?>? actionArgs = null;
                if (cmd.TryGetProperty("args", out var argsElem))
                {
                    actionArgs = new Dictionary<string, object?>();
                    foreach (var prop in argsElem.EnumerateObject())
                    {
                        actionArgs[prop.Name] = prop.Value.ValueKind switch
                        {
                            JsonValueKind.Number => prop.Value.GetInt32(),
                            JsonValueKind.String => prop.Value.GetString(),
                            JsonValueKind.True => true,
                            JsonValueKind.False => false,
                            _ => prop.Value.ToString(),
                        };
                    }
                }
                return sim.ExecuteAction(action, actionArgs);
            }

            case "load_save":
            {
                var savePath = cmd.TryGetProperty("path", out var sp) ? sp.GetString() : null;
                var saveJson = cmd.TryGetProperty("json", out var sj) ? sj.GetString() : null;
                if (saveJson == null && savePath != null)
                {
                    if (!File.Exists(savePath))
                        return new Dictionary<string, object?> { ["type"] = "error", ["message"] = $"Save file not found: {savePath}" };
                    saveJson = File.ReadAllText(savePath);
                }
                if (saveJson == null)
                    return new Dictionary<string, object?> { ["type"] = "error", ["message"] = "Provide 'path' or 'json' for load_save" };
                var loadLang = cmd.TryGetProperty("lang", out var le) ? (le.GetString() ?? "en") : "en";
                return sim.LoadSave(saveJson, loadLang);
            }
            case "get_map":
                return sim.GetFullMap();

            case "set_player":
            {
                var args = new Dictionary<string, JsonElement>();
                foreach (var prop in cmd.EnumerateObject())
                    if (prop.Name != "cmd") args[prop.Name] = prop.Value;
                return sim.SetPlayer(args);
            }

            case "enter_room":
            {
                var roomType = cmd.TryGetProperty("type", out var rt) ? rt.GetString() ?? "" : "";
                var encounter = cmd.TryGetProperty("encounter", out var enc) ? enc.GetString() : null;
                var eventId = cmd.TryGetProperty("event", out var ev) ? ev.GetString() : null;
                return sim.EnterRoom(roomType, encounter, eventId);
            }

            case "set_draw_order":
            {
                var cards = new List<string>();
                if (cmd.TryGetProperty("cards", out var cardsArr))
                    foreach (var c in cardsArr.EnumerateArray())
                        cards.Add(c.GetString() ?? "");
                return sim.SetDrawOrder(cards);
            }

            case "write_continue_save":
            {
                var outputPath = cmd.TryGetProperty("path", out var op) ? op.GetString() : null;
                return sim.SaveCheckpoint(outputPath);
            }

            case "save_state":
                return sim.SaveState();

            case "load_state":
            {
                var stateJson = cmd.TryGetProperty("state_json", out var sj) ? sj.GetString() : null;
                if (string.IsNullOrEmpty(stateJson))
                    return new Dictionary<string, object?> { ["type"] = "error", ["message"] = "load_state requires 'state_json'" };
                string? reseedRng = null;
                if (cmd.TryGetProperty("reseed_rng", out var rr) && rr.ValueKind != JsonValueKind.Null)
                {
                    reseedRng = rr.ValueKind == JsonValueKind.String ? rr.GetString() : rr.GetRawText();
                }
                var loadLang = cmd.TryGetProperty("lang", out var le) && le.ValueKind == JsonValueKind.String ? le.GetString() : null;
                return sim.LoadState(stateJson, reseedRng, loadLang);
            }

            case "cache_combat_checkpoint":
            {
                var stateJson = cmd.TryGetProperty("state_json", out var sj) && sj.ValueKind == JsonValueKind.String
                    ? sj.GetString()
                    : null;
                if (string.IsNullOrEmpty(stateJson))
                    return new Dictionary<string, object?> { ["type"] = "error", ["message"] = "cache_combat_checkpoint requires 'state_json'" };
                var transitions = cmd.TryGetProperty("transitions", out var trEl)
                    ? ReplayAction.ParseList(trEl)
                    : new List<ReplayAction>();
                return sim.CacheCombatCheckpoint(stateJson, transitions);
            }

            case "eval_combat_candidates":
            {
                var history = cmd.TryGetProperty("history", out var hEl)
                    ? ReplayAction.ParseList(hEl)
                    : new List<ReplayAction>();
                var candidates = cmd.TryGetProperty("candidates", out var cEl)
                    ? ReplayAction.ParseList(cEl)
                    : new List<ReplayAction>();
                var crnSeeds = new List<ulong>();
                if (cmd.TryGetProperty("crn_seeds", out var seedsEl) && seedsEl.ValueKind == JsonValueKind.Array)
                {
                    foreach (var sEl in seedsEl.EnumerateArray())
                    {
                        if (sEl.ValueKind == JsonValueKind.Number)
                        {
                            if (sEl.TryGetUInt64(out var uv)) crnSeeds.Add(uv);
                            else if (sEl.TryGetInt64(out var lv)) crnSeeds.Add(unchecked((ulong)lv));
                        }
                    }
                }
                int horizon = cmd.TryGetProperty("horizon", out var horEl) && horEl.ValueKind == JsonValueKind.Number ? horEl.GetInt32() : 4;
                int act = cmd.TryGetProperty("act", out var actEl) && actEl.ValueKind == JsonValueKind.Number ? actEl.GetInt32() : 1;
                int floor = cmd.TryGetProperty("floor", out var flEl) && flEl.ValueKind == JsonValueKind.Number ? flEl.GetInt32() : 1;
                int roomType = cmd.TryGetProperty("room_type", out var rtEl) && rtEl.ValueKind == JsonValueKind.Number ? rtEl.GetInt32() : 0;
                int bossId = cmd.TryGetProperty("boss_id", out var biEl) && biEl.ValueKind == JsonValueKind.Number ? biEl.GetInt32() : 0;
                float richAzW = cmd.TryGetProperty("rich_az_w", out var razEl) && razEl.ValueKind == JsonValueKind.Number ? (float)razEl.GetDouble() : 4200.0f;
                float richHpW = cmd.TryGetProperty("rich_hp_w", out var rhpEl) && rhpEl.ValueKind == JsonValueKind.Number ? (float)rhpEl.GetDouble() : 40.0f;
                float richRunW = cmd.TryGetProperty("rich_run_w", out var rrnEl) && rrnEl.ValueKind == JsonValueKind.Number ? (float)rrnEl.GetDouble() : 1100.0f;
                float azPolW = cmd.TryGetProperty("az_pol_w", out var apEl) && apEl.ValueKind == JsonValueKind.Number ? (float)apEl.GetDouble() : 35.0f;
                int potionsUsed = cmd.TryGetProperty("potions_used_this_combat", out var puEl) && puEl.ValueKind == JsonValueKind.Number ? puEl.GetInt32() : 0;
                return sim.EvalCombatCandidates(
                    history, candidates, crnSeeds, horizon,
                    act, floor, roomType, bossId,
                    richAzW, richHpW, richRunW, azPolW,
                    potionsUsed);
            }

            case "eval_combat_turn_beam":
            {
                var history = cmd.TryGetProperty("history", out var hEl)
                    ? ReplayAction.ParseList(hEl)
                    : new List<ReplayAction>();
                var rootCands = cmd.TryGetProperty("root_candidates", out var rcEl)
                    ? ReplayAction.ParseList(rcEl)
                    : new List<ReplayAction>();
                ulong beamSeed = 1UL;
                if (cmd.TryGetProperty("beam_seed", out var bsEl) && bsEl.ValueKind == JsonValueKind.Number)
                {
                    if (bsEl.TryGetUInt64(out var uv)) beamSeed = uv;
                    else if (bsEl.TryGetInt64(out var lv)) beamSeed = unchecked((ulong)lv);
                }
                int beamWidth = cmd.TryGetProperty("beam_width", out var bwEl) && bwEl.ValueKind == JsonValueKind.Number ? bwEl.GetInt32() : 4;
                int maxDepth = cmd.TryGetProperty("max_depth", out var mdEl) && mdEl.ValueKind == JsonValueKind.Number ? mdEl.GetInt32() : 6;
                int maxNodeEvals = cmd.TryGetProperty("max_node_evals", out var meEl) && meEl.ValueKind == JsonValueKind.Number ? meEl.GetInt32() : 28;
                int maxReturnLines = cmd.TryGetProperty("max_return_lines", out var mrEl) && mrEl.ValueKind == JsonValueKind.Number ? mrEl.GetInt32() : 6;
                int act = cmd.TryGetProperty("act", out var actEl) && actEl.ValueKind == JsonValueKind.Number ? actEl.GetInt32() : 1;
                int floor = cmd.TryGetProperty("floor", out var flEl) && flEl.ValueKind == JsonValueKind.Number ? flEl.GetInt32() : 1;
                int roomType = cmd.TryGetProperty("room_type", out var rtEl) && rtEl.ValueKind == JsonValueKind.Number ? rtEl.GetInt32() : 0;
                int bossId = cmd.TryGetProperty("boss_id", out var biEl) && biEl.ValueKind == JsonValueKind.Number ? biEl.GetInt32() : 0;
                float richAzW = cmd.TryGetProperty("rich_az_w", out var razEl) && razEl.ValueKind == JsonValueKind.Number ? (float)razEl.GetDouble() : 4200.0f;
                float richHpW = cmd.TryGetProperty("rich_hp_w", out var rhpEl) && rhpEl.ValueKind == JsonValueKind.Number ? (float)rhpEl.GetDouble() : 40.0f;
                float richRunW = cmd.TryGetProperty("rich_run_w", out var rrnEl) && rrnEl.ValueKind == JsonValueKind.Number ? (float)rrnEl.GetDouble() : 1100.0f;
                float azPolW = cmd.TryGetProperty("az_pol_w", out var apEl) && apEl.ValueKind == JsonValueKind.Number ? (float)apEl.GetDouble() : 35.0f;
                int potionsUsed = cmd.TryGetProperty("potions_used_this_combat", out var puEl) && puEl.ValueKind == JsonValueKind.Number ? puEl.GetInt32() : 0;
                return sim.EvalCombatTurnBeam(
                    history, rootCands, beamSeed,
                    beamWidth, maxDepth, maxNodeEvals, maxReturnLines,
                    act, floor, roomType, bossId,
                    richAzW, richHpW, richRunW, azPolW,
                    potionsUsed);
            }

            case "eval_combat_sequences":
            {
                var history = cmd.TryGetProperty("history", out var hEl)
                    ? ReplayAction.ParseList(hEl)
                    : new List<ReplayAction>();
                var sequences = cmd.TryGetProperty("sequences", out var seqEl)
                    ? ReplaySequence.ParseList(seqEl)
                    : new List<ReplaySequence>();
                var crnSeeds = new List<ulong>();
                if (cmd.TryGetProperty("crn_seeds", out var seedsEl) && seedsEl.ValueKind == JsonValueKind.Array)
                {
                    foreach (var sEl in seedsEl.EnumerateArray())
                    {
                        if (sEl.ValueKind == JsonValueKind.Number)
                        {
                            if (sEl.TryGetUInt64(out var uv)) crnSeeds.Add(uv);
                            else if (sEl.TryGetInt64(out var lv)) crnSeeds.Add(unchecked((ulong)lv));
                        }
                    }
                }
                int horizon = cmd.TryGetProperty("horizon", out var horEl) && horEl.ValueKind == JsonValueKind.Number ? horEl.GetInt32() : 4;
                int act = cmd.TryGetProperty("act", out var actEl) && actEl.ValueKind == JsonValueKind.Number ? actEl.GetInt32() : 1;
                int floor = cmd.TryGetProperty("floor", out var flEl) && flEl.ValueKind == JsonValueKind.Number ? flEl.GetInt32() : 1;
                int roomType = cmd.TryGetProperty("room_type", out var rtEl) && rtEl.ValueKind == JsonValueKind.Number ? rtEl.GetInt32() : 0;
                int bossId = cmd.TryGetProperty("boss_id", out var biEl) && biEl.ValueKind == JsonValueKind.Number ? biEl.GetInt32() : 0;
                float richAzW = cmd.TryGetProperty("rich_az_w", out var razEl) && razEl.ValueKind == JsonValueKind.Number ? (float)razEl.GetDouble() : 4200.0f;
                float richHpW = cmd.TryGetProperty("rich_hp_w", out var rhpEl) && rhpEl.ValueKind == JsonValueKind.Number ? (float)rhpEl.GetDouble() : 40.0f;
                float richRunW = cmd.TryGetProperty("rich_run_w", out var rrnEl) && rrnEl.ValueKind == JsonValueKind.Number ? (float)rrnEl.GetDouble() : 1100.0f;
                float azPolW = cmd.TryGetProperty("az_pol_w", out var apEl) && apEl.ValueKind == JsonValueKind.Number ? (float)apEl.GetDouble() : 35.0f;
                int potionsUsed = cmd.TryGetProperty("potions_used_this_combat", out var puEl) && puEl.ValueKind == JsonValueKind.Number ? puEl.GetInt32() : 0;
                return sim.EvalCombatSequences(
                    history, sequences, crnSeeds, horizon,
                    act, floor, roomType, bossId,
                    richAzW, richHpW, richRunW, azPolW,
                    potionsUsed);
            }

            case "debug_extract_features":
            {
                int act = cmd.TryGetProperty("act", out var actEl) && actEl.ValueKind == JsonValueKind.Number ? actEl.GetInt32() : 1;
                int floor = cmd.TryGetProperty("floor", out var flEl) && flEl.ValueKind == JsonValueKind.Number ? flEl.GetInt32() : 1;
                int roomType = cmd.TryGetProperty("room_type", out var rtEl) && rtEl.ValueKind == JsonValueKind.Number ? rtEl.GetInt32() : 0;
                int bossId = cmd.TryGetProperty("boss_id", out var biEl) && biEl.ValueKind == JsonValueKind.Number ? biEl.GetInt32() : 0;
                return sim.DebugExtractFeatures(act, floor, roomType, bossId);
            }

            case "quit":
            {
                var outputPath = cmd.TryGetProperty("path", out var op) ? op.GetString() : null;
                if (!string.IsNullOrEmpty(outputPath))
                {
                    var saveResult = sim.SaveCheckpoint(outputPath);
                    bool saveOk = saveResult.TryGetValue("success", out var sObj) && sObj is bool b && b;
                    if (!saveOk)
                    {
                        // Save failed — do NOT clean up so the caller can retry with a different path.
                        return new Dictionary<string, object?>
                        {
                            ["type"] = "save_error",
                            ["save"] = saveResult,
                        };
                    }
                    sim.CleanUp();
                    return new Dictionary<string, object?>
                    {
                        ["type"] = "quit_result",
                        ["success"] = true,
                        ["save"] = saveResult,
                    };
                }
                sim.CleanUp();
                return new Dictionary<string, object?>
                {
                    ["type"] = "quit_result",
                    ["success"] = true,
                    ["save"] = null,
                };
            }

            default:
                return new Dictionary<string, object?> { ["type"] = "error", ["message"] = $"Unknown command: {cmdType}" };
        }
    }

    private static readonly Stream StdOut = Console.OpenStandardOutput();
    private static readonly ArrayBufferWriter<byte> OutBuffer = new(16384);
    private static readonly byte[] NewLineByte = { (byte)'\n' };

    static void WriteLine(Dictionary<string, object?> data)
    {
        OutBuffer.Clear();
        using (var writer = new Utf8JsonWriter(OutBuffer))
        {
            JsonSerializer.Serialize(writer, data, JsonOpts);
        }
        OutBuffer.Write(NewLineByte);
        StdOut.Write(OutBuffer.WrittenSpan);
        StdOut.Flush();
    }
}
