(function () {
  "use strict";

  const $ = (sel, root = document) => root.querySelector(sel);

  const jobList = $("#jobList");
  const launchForm = $("#launchForm");
  const launchBtn = $("#launchBtn");
  const scenarioSelect = $("#scenario");
  const scenarioDetail = $("#scenarioDetail");
  const serverStatus = $("#serverStatus");
  const refreshJobs = $("#refreshJobs");
  const template = $("#jobCardTemplate");

  /** @type {Map<string, {el: HTMLElement, stream?: EventSource, streamDone?: boolean, state: object}>} */
  const cards = new Map();
  /** @type {Record<string, object>} */
  let scenariosById = {};
  let pollTimer = null;

  async function api(path, options = {}) {
    const res = await fetch(path, {
      headers: { "Content-Type": "application/json", ...options.headers },
      ...options,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || res.statusText);
    return data;
  }

  function statusBadgeClass(status) {
    return `badge badge--${status || "queued"}`;
  }

  function formatScenario(job) {
    return job.scenario_id || job.scenario_path || "scenario";
  }

  function mergeJob(entry, patch) {
    entry.state.job = { ...(entry.state.job || {}), ...patch };
    return entry.state.job;
  }

  function closeStream(entry) {
    if (!entry.stream) return;
    entry.stream.close();
    entry.stream = undefined;
    entry.streamDone = true;
  }

  function upsertCard(job) {
    let entry = cards.get(job.id);
    if (!entry) {
      const frag = template.content.cloneNode(true);
      const el = frag.querySelector(".job-card");
      el.dataset.jobId = job.id;
      jobList.querySelector(".empty")?.remove();
      jobList.prepend(el);
      entry = { el, state: { job } };
      cards.set(job.id, entry);

      $(".job-cancel", el).addEventListener("click", async (ev) => {
        const btn = ev.currentTarget;
        btn.disabled = true;
        try {
          await api(`/api/jobs/${job.id}/cancel`, { method: "POST" });
        } catch (err) {
          alert(err.message);
          btn.disabled = false;
        }
      });

      if (!entry.streamDone) connectStream(job.id, el);
    } else {
      mergeJob(entry, job);
    }
    renderCard(entry.el, entry.state.job, entry.state);
    schedulePoll();
    return entry;
  }

  function renderCard(el, job, live) {
    const name = formatScenario(job);
    $(".job-card__char", el).textContent = name;
    $(".job-card__meta", el).textContent =
      `Job ${job.id}${job.exact ? " · exact" : ""} · ${job.scenario_path || ""}`;

    const badge = $(".job-card__status", el);
    badge.textContent = job.status;
    badge.className = statusBadgeClass(job.status);
    el.classList.toggle("job-card--running", job.status === "running");

    const bar = $(".progress-bar", el);
    bar.classList.toggle("progress-bar--indeterminate", job.status === "running");
    if (job.status === "finished" || job.status === "cancelled") {
      bar.classList.remove("progress-bar--indeterminate");
      $(".progress-bar__fill", el).style.width = "100%";
    }

    $(".job-card__run-line", el).textContent =
      job.status === "running"
        ? "Searching combat state space…"
        : job.status === "finished"
          ? summarizeResult(job.result)
          : job.status === "cancelled"
            ? "Cancelled"
            : "Queued";

    const prog = live.last || job.last_progress || {};
    $(".stat-algorithm", el).textContent = prog.algorithm || (job.exact ? "exact" : "beam");
    $(".stat-states", el).textContent =
      prog.states_evaluated != null ? String(prog.states_evaluated) : "—";
    $(".stat-frontier", el).textContent =
      prog.frontier_size != null ? String(prog.frontier_size) : "—";
    const hpLine =
      prog.best_ending_hp != null
        ? `${prog.best_ending_hp} (${prog.best_damage_taken ?? "?"} dmg)`
        : "—";
    $(".stat-hp", el).textContent = hpLine;

    const resultBlock = $(".job-card__result", el);
    if (job.result && job.status === "finished") {
      resultBlock.hidden = false;
      $(".result-json", el).textContent = JSON.stringify(job.result, null, 2);
    } else {
      resultBlock.hidden = true;
    }

    $(".job-card__summary", el).textContent =
      job.status === "finished" ? summarizeResult(job.result) : job.error || "";

    const reportLink = $(".job-report", el);
    if (job.report_url) {
      reportLink.hidden = false;
      reportLink.href = job.report_url;
    } else {
      reportLink.hidden = true;
      reportLink.removeAttribute("href");
    }

    const cancelBtn = $(".job-cancel", el);
    cancelBtn.hidden = job.status !== "running" && job.status !== "queued";
    cancelBtn.disabled = job.status !== "running";
  }

  function summarizeResult(result) {
    if (!result) return "No result";
    if (result.status === "error") return `Error: ${result.error}`;
    const outcome = result.victory ? "Victory" : "No victory";
    const hp = `${result.starting_hp ?? "?"} → ${result.ending_hp ?? "?"}`;
    const dmg = result.damage_taken != null ? `, ${result.damage_taken} dmg` : "";
    return `${result.status}: ${outcome}, HP ${hp}${dmg}, ${result.turns ?? "?"} turns, ${(result.actions || []).length} actions`;
  }

  function appendLog(el, text, cls) {
    const log = $(".event-log", el);
    const li = document.createElement("li");
    if (cls) li.className = cls;
    li.textContent = text;
    log.prepend(li);
    while (log.children.length > 80) log.lastChild?.remove();
  }

  function connectStream(jobId, el) {
    const entry = cards.get(jobId);
    if (!entry || entry.stream || entry.streamDone) return;

    const es = new EventSource(`/api/jobs/${jobId}/stream`);
    entry.stream = es;

    es.onmessage = (ev) => {
      let data;
      try {
        data = JSON.parse(ev.data);
      } catch {
        return;
      }
      handleEvent(jobId, el, data);
    };

    es.onerror = () => {
      const job = entry.state.job;
      if (job && (job.status === "finished" || job.status === "cancelled")) {
        closeStream(entry);
      }
    };
  }

  function handleEvent(jobId, el, data) {
    const entry = cards.get(jobId);
    if (!entry) return;
    const e = data.event;

    if (e === "job_started" || e === "job_updated") {
      mergeJob(entry, data);
      renderCard(el, entry.state.job, entry.state);
      return;
    }

    if (e === "solve_progress") {
      entry.state.last = data;
      mergeJob(entry, { status: "running", last_progress: data });
      renderCard(el, entry.state.job, entry.state);
      return;
    }

    if (e === "scenario_loaded") {
      appendLog(el, `Loaded ${data.name} · ${data.character} vs ${data.encounter}`);
      return;
    }

    if (e === "solve_finished") {
      mergeJob(entry, { result: data.result });
      const r = data.result || {};
      appendLog(el, `■ ${summarizeResult(r)}`, r.victory ? "win" : "loss");
      renderCard(el, entry.state.job, entry.state);
      return;
    }

    if (e === "report_ready") {
      mergeJob(entry, {
        report_url: data.report_url,
        report_path: data.report_path,
        result_json_path: data.result_json_path,
      });
      appendLog(el, `Report: ${data.report_url}`);
      renderCard(el, entry.state.job, entry.state);
      return;
    }

    if (e === "solve_error") {
      mergeJob(entry, { error: data.message });
      appendLog(el, `Error: ${data.message}`, "loss");
      renderCard(el, entry.state.job, entry.state);
      return;
    }

    if (e === "job_finished" || e === "job_cancelled") {
      mergeJob(entry, {
        status: data.status,
        result: data.result,
        error: data.error,
        report_url: data.report_url,
        report_path: data.report_path,
        result_json_path: data.result_json_path,
        last_progress: data.last_progress,
      });
      renderCard(el, entry.state.job, entry.state);
      closeStream(entry);
      refreshJob(jobId).catch(() => {});
      schedulePoll();
      return;
    }
  }

  async function refreshJob(jobId) {
    const job = await api(`/api/jobs/${jobId}`);
    const entry = upsertCard(job);
    if (job.status === "finished" || job.status === "cancelled") {
      closeStream(entry);
    }
  }

  function schedulePoll() {
    if (pollTimer) return;
    pollTimer = window.setInterval(async () => {
      const running = [...cards.values()].filter(
        (e) => e.state.job && (e.state.job.status === "running" || e.state.job.status === "queued"),
      );
      if (!running.length) {
        clearInterval(pollTimer);
        pollTimer = null;
        return;
      }
      for (const entry of running) {
        try {
          await refreshJob(entry.state.job.id);
        } catch {
          /* ignore transient poll errors */
        }
      }
    }, 2000);
  }

  function updateScenarioDetail() {
    const s = scenariosById[scenarioSelect.value];
    if (!s || s.broken) {
      scenarioDetail.hidden = true;
      return;
    }
    scenarioDetail.hidden = false;
    const mode = s.algorithm === "exact" ? "exact (from scenario)" : s.algorithm;
    scenarioDetail.textContent = `${s.character} · ${s.encounter} · ${mode}`;
  }

  async function loadMeta() {
    const meta = await api("/api/meta");
    scenarioSelect.innerHTML = "";
    scenariosById = {};
    for (const s of meta.scenarios) {
      scenariosById[s.id] = s;
      const opt = document.createElement("option");
      opt.value = s.id;
      opt.textContent = s.broken ? `${s.id} (broken)` : s.name;
      opt.disabled = !!s.broken;
      scenarioSelect.appendChild(opt);
    }
    scenarioSelect.addEventListener("change", updateScenarioDetail);
    updateScenarioDetail();
    serverStatus.textContent = "Server ready";
    serverStatus.classList.add("header-meta--ok");
  }

  async function loadJobs() {
    const { jobs } = await api("/api/jobs");
    if (!jobs.length) {
      if (!cards.size) {
        jobList.innerHTML = '<p class="empty">No solves yet. Pick a scenario and press Solve.</p>';
      }
      return;
    }
    for (const job of jobs) {
      const entry = upsertCard(job);
      if (job.status === "running" || job.status === "queued") {
        connectStream(job.id, entry.el);
      } else {
        closeStream(entry);
      }
    }
  }

  launchForm.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    launchBtn.disabled = true;
    try {
      const job = await api("/api/jobs", {
        method: "POST",
        body: JSON.stringify({
          scenario_id: scenarioSelect.value,
          exact: $("#exactSearch").checked,
        }),
      });
      upsertCard(job);
    } catch (err) {
      alert(err.message);
    } finally {
      launchBtn.disabled = false;
    }
  });

  refreshJobs.addEventListener("click", () => loadJobs().catch(showError));

  function showError(err) {
    serverStatus.textContent = err.message;
    serverStatus.classList.remove("header-meta--ok");
  }

  loadMeta().then(loadJobs).catch(showError);
})();
