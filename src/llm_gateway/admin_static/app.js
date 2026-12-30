"use strict";

const TAB_META = {
  overview: ["Overview", "Monthly usage, budgets and reservations"],
  clients: ["Clients", "List and provision gateway clients"],
  keys: ["API Keys", "Issue one-time keys and revoke existing keys"],
  budgets: ["Budgets", "View and update per-client UTC monthly budgets"],
  accounting: ["Accounting", "Per-client tokens, costs and outstanding holds"],
  monitoring: ["Monitoring", "Direct link to the configured Grafana dashboard"],
};

const state = {
  csrfToken: null,
  activeTab: "overview",
  data: null,
  issuedKey: null,
};

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

function clear(node) {
  while (node.firstChild) node.removeChild(node.firstChild);
}

function show(node, visible) {
  node.classList.toggle("hidden", !visible);
}

function safeHttpUrl(raw) {
  if (!raw || typeof raw !== "string") return null;
  try {
    const parsed = new URL(raw);
    return parsed.protocol === "http:" || parsed.protocol === "https:" ? parsed.href : null;
  } catch {
    return null;
  }
}

function formatUtcTimestamp(iso) {
  if (!iso) return "—";
  const parsed = new Date(iso);
  if (Number.isNaN(parsed.getTime())) return iso;
  return parsed.toISOString().replace("T", " ").slice(0, 19) + " UTC";
}

function formatHoldSummary(usage) {
  const holds = usage.pending_attempts + usage.unresolved_attempts;
  const usd = "$" + usage.reserved_usd;
  if (usage.unbounded_attempts > 0) {
    return `${usd} + ${usage.unbounded_attempts} unbounded`;
  }
  return holds > 0 ? `${usd} (${holds})` : usd;
}

function setBanner(message, kind = "ok") {
  const banner = document.getElementById("status-banner");
  if (!message) {
    clear(banner);
    show(banner, false);
    return;
  }
  banner.className = `banner banner-${kind}`;
  banner.textContent = message;
  show(banner, true);
}

function showView(name) {
  show(document.getElementById("loading-view"), name === "loading");
  show(document.getElementById("login-view"), name === "login");
  show(document.getElementById("app-view"), name === "app");
}

function clearIssuedKey() {
  state.issuedKey = null;
  document.getElementById("issued-key-value").textContent = "";
  show(document.getElementById("issued-key-banner"), false);
}

function showIssuedKey(issued, clientName) {
  state.issuedKey = issued.api_key;
  document.getElementById("issued-key-meta").textContent =
    `Key #${issued.key_id} for ${clientName} (#${issued.client_id}). Copy and store it now — it will not be shown again.`;
  document.getElementById("issued-key-value").textContent = issued.api_key;
  document.getElementById("copy-key-btn").textContent = "Copy key";
  show(document.getElementById("issued-key-banner"), true);
}

async function apiRequest(path, { method = "GET", body = undefined } = {}) {
  const headers = {};
  const init = { method, credentials: "same-origin", headers };
  if (method !== "GET" && method !== "HEAD" && state.csrfToken) {
    headers["X-CSRF-Token"] = state.csrfToken;
  }
  if (body !== undefined) {
    headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(body);
  }
  const response = await fetch(path, init);
  let payload = null;
  try {
    payload = await response.json();
  } catch {
    payload = null;
  }
  if (!response.ok) {
    const message = payload && payload.error && payload.error.message
      ? payload.error.message
      : `Request failed with status ${response.status}.`;
    const err = new Error(message);
    err.status = response.status;
    err.code = payload && payload.error ? payload.error.code : null;
    throw err;
  }
  return payload;
}

function setActiveTab(tab) {
  if (!TAB_META[tab]) return;
  state.activeTab = tab;
  const [title, subtitle] = TAB_META[tab];
  document.getElementById("page-title").textContent = title;
  document.getElementById("page-subtitle").textContent = subtitle;
  document.querySelectorAll(".nav-link").forEach((btn) => {
    btn.classList.toggle("is-active", btn.dataset.tab === tab);
  });
  Object.keys(TAB_META).forEach((key) => {
    show(document.getElementById(`tab-${key}`), key === tab);
  });
}

function makeKpiCard(label, value, sub, { mono = false, warn = false } = {}) {
  const card = el("div", warn ? "kpi-card kpi-warn" : "kpi-card");
  card.appendChild(el("div", "kpi-label", label));
  card.appendChild(el("div", mono ? "kpi-value mono" : "kpi-value", value));
  if (sub) card.appendChild(el("div", "kpi-sub", sub));
  return card;
}

function makeTable(headers, rows, emptyText) {
  if (!rows.length) {
    return el("div", "empty-state", emptyText);
  }
  const table = el("table");
  const thead = el("thead");
  const headRow = el("tr");
  for (const header of headers) {
    const th = el("th", header.num ? "num" : "", header.label);
    headRow.appendChild(th);
  }
  thead.appendChild(headRow);
  table.appendChild(thead);

  const tbody = el("tbody");
  for (const cells of rows) {
    const tr = el("tr");
    for (let i = 0; i < cells.length; i++) {
      const cell = cells[i];
      const td = el("td", headers[i].num ? "num" : "");
      if (cell instanceof Node) {
        td.appendChild(cell);
      } else {
        td.textContent = String(cell);
      }
      tr.appendChild(td);
    }
    tbody.appendChild(tr);
  }
  table.appendChild(tbody);
  return table;
}

function renderOverview(data) {
  const s = data.summary;
  const holdsCount = s.pending_attempts + s.unresolved_attempts;
  const kpis = document.getElementById("overview-kpis");
  clear(kpis);
  kpis.appendChild(
    makeKpiCard(
      "Clients",
      String(s.total_clients),
      `${s.active_clients} active · ${s.disabled_clients} disabled`
    )
  );
  kpis.appendChild(
    makeKpiCard(
      "Active API keys",
      String(s.active_keys),
      `${s.total_keys} total issued`
    )
  );
  kpis.appendChild(
    makeKpiCard(
      "Monthly tokens",
      s.total_tokens.toLocaleString("en-US"),
      `${s.input_tokens.toLocaleString("en-US")} in · ${s.output_tokens.toLocaleString("en-US")} out`,
      { mono: true }
    )
  );
  kpis.appendChild(
    makeKpiCard(
      "Committed cost",
      "$" + s.committed_cost_usd,
      `$${s.recorded_cost_usd} recorded · $${s.reconciled_cost_usd} reconciled`,
      { mono: true }
    )
  );
  const holdSub = s.unbounded_attempts > 0
    ? `${holdsCount} holds (${s.unbounded_attempts} unbounded)`
    : `${s.pending_attempts} pending · ${s.unresolved_attempts} unresolved`;
  kpis.appendChild(
    makeKpiCard(
      "Outstanding reservations",
      "$" + s.reserved_usd,
      holdSub,
      { mono: true, warn: holdsCount > 0 || s.unbounded_attempts > 0 }
    )
  );

  const grafana = safeHttpUrl(data.grafana_url);
  const overviewLink = document.getElementById("overview-grafana-link");
  if (grafana) {
    overviewLink.href = grafana;
    show(overviewLink, true);
  } else {
    overviewLink.removeAttribute("href");
    show(overviewLink, false);
  }

  const wrap = document.getElementById("overview-table-wrap");
  clear(wrap);
  const headers = [
    { label: "Client" },
    { label: "Status" },
    { label: "Tokens", num: true },
    { label: "Committed (USD)", num: true },
    { label: "Held (USD)", num: true },
    { label: "Budget (USD)", num: true },
  ];
  const rows = data.clients.map((c) => {
    const status = el("span", c.disabled ? "badge badge-neutral" : "badge badge-ok", c.disabled ? "Disabled" : "Active");
    const holdNode = el(
      "span",
      c.usage.unbounded_attempts > 0 || c.usage.pending_attempts + c.usage.unresolved_attempts > 0 ? "mono text-warn" : "mono",
      formatHoldSummary(c.usage)
    );
    return [
      `${c.name} (#${c.client_id})`,
      status,
      c.usage.total_tokens.toLocaleString("en-US"),
      "$" + c.usage.committed_cost_usd,
      holdNode,
      c.monthly_budget_usd === null ? "Unlimited" : "$" + c.monthly_budget_usd,
    ];
  });
  wrap.appendChild(makeTable(headers, rows, "No clients created yet."));
}

function renderClients(data) {
  const wrap = document.getElementById("clients-table-wrap");
  clear(wrap);
  const headers = [
    { label: "ID", num: true },
    { label: "Name" },
    { label: "Status" },
    { label: "Rate limit", num: true },
    { label: "Monthly budget", num: true },
    { label: "Action" },
  ];
  const rows = data.clients.map((c) => {
    const status = el("span", c.disabled ? "badge badge-neutral" : "badge badge-ok", c.disabled ? "Disabled" : "Active");
    const actionBtn = el("button", "btn btn-secondary btn-sm", "Issue key");
    actionBtn.type = "button";
    actionBtn.disabled = c.disabled;
    actionBtn.addEventListener("click", () => handleIssueKey(c.client_id, c.name));
    return [
      String(c.client_id),
      c.name,
      status,
      `${c.rpm} rpm / ${c.burst} burst`,
      c.monthly_budget_usd === null ? "Unlimited" : "$" + c.monthly_budget_usd,
      actionBtn,
    ];
  });
  wrap.appendChild(makeTable(headers, rows, "No clients created yet."));
}

function renderKeys(data) {
  const select = document.getElementById("issue-client-select");
  const previous = select.value;
  clear(select);
  const activeClients = data.clients.filter((c) => !c.disabled);
  if (!activeClients.length) {
    const option = el("option", "", "No active clients available");
    option.value = "";
    select.appendChild(option);
    document.getElementById("issue-key-submit").disabled = true;
  } else {
    for (const client of activeClients) {
      const option = el("option", "", `${client.name} (#${client.client_id})`);
      option.value = String(client.client_id);
      select.appendChild(option);
    }
    if (activeClients.some((c) => String(c.client_id) === previous)) {
      select.value = previous;
    }
    document.getElementById("issue-key-submit").disabled = false;
  }

  const wrap = document.getElementById("keys-table-wrap");
  clear(wrap);
  const headers = [
    { label: "Key ID", num: true },
    { label: "Client" },
    { label: "Created" },
    { label: "Status" },
    { label: "Revoked" },
    { label: "Action" },
  ];
  const rows = data.keys.map((k) => {
    const status = el("span", k.revoked ? "badge badge-neutral" : "badge badge-ok", k.revoked ? "Revoked" : "Active");
    let action;
    if (k.revoked) {
      action = el("span", "muted", "—");
    } else {
      const btn = el("button", "btn btn-danger btn-sm", "Revoke");
      btn.type = "button";
      btn.addEventListener("click", () => handleRevokeKey(k.key_id));
      action = btn;
    }
    return [
      String(k.key_id),
      `${k.client_name} (#${k.client_id})`,
      formatUtcTimestamp(k.created_at),
      status,
      formatUtcTimestamp(k.revoked_at),
      action,
    ];
  });
  wrap.appendChild(makeTable(headers, rows, "No API keys issued yet."));
}

function renderBudgets(data) {
  const wrap = document.getElementById("budgets-table-wrap");
  clear(wrap);
  const headers = [
    { label: "Client" },
    { label: "Current budget", num: true },
    { label: "Committed", num: true },
    { label: "Held", num: true },
    { label: "Remaining", num: true },
    { label: "Update budget" },
  ];
  const rows = data.clients.map((c) => {
    let remainingNode;
    if (c.monthly_budget_usd === null) {
      remainingNode = el("span", "muted", "Unlimited");
    } else if (c.usage.unbounded_attempts > 0) {
      remainingNode = el("span", "text-warn", "Unbounded hold");
    } else {
      remainingNode = el(
        "span",
        c.over_budget ? "mono text-err" : "mono",
        "$" + c.remaining_usd
      );
    }

    const form = el("form", "budget-form");
    const input = el("input");
    input.type = "text";
    input.value = c.monthly_budget_usd === null ? "unlimited" : c.monthly_budget_usd;
    input.setAttribute("aria-label", `Monthly budget USD for ${c.name}`);
    input.placeholder = "unlimited";
    const saveBtn = el("button", "btn btn-secondary btn-sm", "Save");
    saveBtn.type = "submit";
    form.appendChild(input);
    form.appendChild(saveBtn);
    form.addEventListener("submit", (event) => {
      event.preventDefault();
      handleUpdateBudget(c.client_id, c.name, input.value, saveBtn);
    });

    return [
      `${c.name} (#${c.client_id})`,
      c.monthly_budget_usd === null ? "Unlimited" : "$" + c.monthly_budget_usd,
      "$" + c.usage.committed_cost_usd,
      formatHoldSummary(c.usage),
      remainingNode,
      form,
    ];
  });
  wrap.appendChild(makeTable(headers, rows, "No clients created yet."));
}

function renderAccounting(data) {
  const s = data.summary;
  const kpis = document.getElementById("accounting-kpis");
  clear(kpis);
  kpis.appendChild(makeKpiCard("Attempts", s.attempts.toLocaleString("en-US"), `Period ${data.period} (UTC)`));
  kpis.appendChild(makeKpiCard("Recorded cost", "$" + s.recorded_cost_usd, "From provider-reported usage", { mono: true }));
  kpis.appendChild(makeKpiCard("Reconciled cost", "$" + s.reconciled_cost_usd, "Manually reconciled via CLI", { mono: true }));
  kpis.appendChild(
    makeKpiCard(
      "Outstanding holds",
      "$" + s.reserved_usd,
      `${s.pending_attempts} pending · ${s.unresolved_attempts} unresolved · ${s.unbounded_attempts} unbounded`,
      { mono: true, warn: s.pending_attempts + s.unresolved_attempts + s.unbounded_attempts > 0 }
    )
  );

  const wrap = document.getElementById("accounting-table-wrap");
  clear(wrap);
  const headers = [
    { label: "Client" },
    { label: "Attempts", num: true },
    { label: "Input tokens", num: true },
    { label: "Output tokens", num: true },
    { label: "Total tokens", num: true },
    { label: "Recorded (USD)", num: true },
    { label: "Reconciled (USD)", num: true },
    { label: "Held (USD)", num: true },
    { label: "Holds" },
  ];
  const rows = data.clients.map((c) => {
    const u = c.usage;
    let holdBadge;
    if (u.unbounded_attempts > 0) {
      holdBadge = el("span", "badge badge-warn", `${u.unbounded_attempts} unbounded`);
    } else if (u.pending_attempts + u.unresolved_attempts > 0) {
      holdBadge = el("span", "badge badge-warn", `${u.pending_attempts}p / ${u.unresolved_attempts}u`);
    } else {
      holdBadge = el("span", "badge badge-ok", "None");
    }
    return [
      `${c.name} (#${c.client_id})`,
      u.attempts.toLocaleString("en-US"),
      u.input_tokens.toLocaleString("en-US"),
      u.output_tokens.toLocaleString("en-US"),
      u.total_tokens.toLocaleString("en-US"),
      "$" + u.recorded_cost_usd,
      "$" + u.reconciled_cost_usd,
      "$" + u.reserved_usd,
      holdBadge,
    ];
  });
  wrap.appendChild(makeTable(headers, rows, "No clients created yet."));
}

function renderMonitoring(data) {
  const grafana = safeHttpUrl(data.grafana_url);
  const configured = document.getElementById("monitoring-configured");
  const unconfigured = document.getElementById("monitoring-unconfigured");
  const link = document.getElementById("monitoring-grafana-link");
  if (grafana) {
    document.getElementById("monitoring-url-text").textContent = grafana;
    link.href = grafana;
    show(configured, true);
    show(unconfigured, false);
  } else {
    link.removeAttribute("href");
    show(configured, false);
    show(unconfigured, true);
  }
}

function renderAll(data) {
  state.data = data;
  document.getElementById("month-input").value = data.period;
  renderOverview(data);
  renderClients(data);
  renderKeys(data);
  renderBudgets(data);
  renderAccounting(data);
  renderMonitoring(data);
}

async function handleAuthLoss(err) {
  if (err && err.status === 401) {
    state.csrfToken = null;
    state.data = null;
    clearIssuedKey();
    setBanner("");
    showLoginError("Your session expired. Sign in again.");
    showView("login");
    return true;
  }
  return false;
}

function showLoginError(message) {
  const box = document.getElementById("login-error");
  box.textContent = message || "";
  show(box, Boolean(message));
}

async function refreshData() {
  const month = document.getElementById("month-input").value;
  const query = month ? `?month=${encodeURIComponent(month)}` : "";
  try {
    const data = await apiRequest(`/admin/api/overview${query}`);
    renderAll(data);
  } catch (err) {
    if (await handleAuthLoss(err)) return;
    setBanner(err.message, "error");
  }
}

async function handleIssueKey(clientId, clientName) {
  try {
    const issued = await apiRequest(`/admin/api/clients/${clientId}/keys`, { method: "POST" });
    showIssuedKey(issued, clientName);
    setBanner(`Issued API key #${issued.key_id} for ${clientName}.`, "ok");
    await refreshData();
  } catch (err) {
    if (await handleAuthLoss(err)) return;
    setBanner(err.message, "error");
  }
}

async function handleRevokeKey(keyId) {
  if (!window.confirm(`Revoke API key #${keyId}? Requests using this key will be rejected immediately.`)) {
    return;
  }
  try {
    await apiRequest(`/admin/api/keys/${keyId}/revoke`, { method: "POST" });
    setBanner(`API key #${keyId} revoked.`, "ok");
    await refreshData();
  } catch (err) {
    if (await handleAuthLoss(err)) return;
    setBanner(err.message, "error");
  }
}

async function handleUpdateBudget(clientId, clientName, rawValue, button) {
  const trimmed = rawValue.trim();
  const monthlyUsd = trimmed === "" ? "unlimited" : trimmed;
  button.disabled = true;
  try {
    const updated = await apiRequest(`/admin/api/clients/${clientId}/budget`, {
      method: "PUT",
      body: { monthly_usd: monthlyUsd },
    });
    const label = updated.monthly_budget_usd === null ? "unlimited" : `$${updated.monthly_budget_usd}`;
    setBanner(`Updated monthly budget for ${clientName} to ${label}.`, "ok");
    await refreshData();
  } catch (err) {
    if (await handleAuthLoss(err)) return;
    setBanner(err.message, "error");
  } finally {
    button.disabled = false;
  }
}

function wireEvents() {
  document.querySelectorAll(".nav-link").forEach((btn) => {
    btn.addEventListener("click", () => setActiveTab(btn.dataset.tab));
  });

  document.getElementById("login-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const input = document.getElementById("admin-token-input");
    const submit = document.getElementById("login-submit");
    const token = input.value;
    showLoginError("");
    submit.disabled = true;
    try {
      const result = await apiRequest("/admin/api/login", { method: "POST", body: { token } });
      input.value = "";
      state.csrfToken = result.csrf_token;
      setBanner("");
      showView("app");
      setActiveTab("overview");
      await refreshData();
    } catch (err) {
      input.value = "";
      showLoginError(err.message);
    } finally {
      submit.disabled = false;
    }
  });

  document.getElementById("logout-btn").addEventListener("click", async () => {
    try {
      await apiRequest("/admin/api/logout", { method: "POST" });
    } catch {
      // Clear local UI state even if the session has already expired.
    }
    state.csrfToken = null;
    state.data = null;
    clearIssuedKey();
    setBanner("");
    showLoginError("");
    showView("login");
  });

  document.getElementById("refresh-btn").addEventListener("click", () => {
    setBanner("");
    refreshData();
  });

  document.getElementById("month-input").addEventListener("change", () => {
    setBanner("");
    refreshData();
  });

  document.getElementById("create-client-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const nameInput = document.getElementById("client-name-input");
    const rpmInput = document.getElementById("client-rpm-input");
    const burstInput = document.getElementById("client-burst-input");
    const budgetInput = document.getElementById("client-budget-input");
    const rpmRaw = rpmInput.value.trim();
    const burstRaw = burstInput.value.trim();
    if (!/^[0-9]+$/.test(rpmRaw) || !/^[0-9]+$/.test(burstRaw)) {
      setBanner("RPM and burst must be whole positive numbers.", "error");
      return;
    }
    const rpm = Number(rpmRaw);
    const burst = Number(burstRaw);
    const budget = budgetInput.value.trim();
    try {
      const created = await apiRequest("/admin/api/clients", {
        method: "POST",
        body: {
          name: nameInput.value,
          rpm: Number.isNaN(rpm) ? 0 : rpm,
          burst: Number.isNaN(burst) ? 0 : burst,
          monthly_usd: budget === "" ? null : budget,
        },
      });
      nameInput.value = "";
      rpmInput.value = "60";
      burstInput.value = "10";
      budgetInput.value = "";
      setBanner(`Created client ${created.name} (#${created.client_id}).`, "ok");
      await refreshData();
    } catch (err) {
      if (await handleAuthLoss(err)) return;
      setBanner(err.message, "error");
    }
  });

  document.getElementById("issue-key-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const select = document.getElementById("issue-client-select");
    const clientId = Number.parseInt(select.value, 10);
    if (Number.isNaN(clientId)) return;
    const client = state.data ? state.data.clients.find((c) => c.client_id === clientId) : null;
    await handleIssueKey(clientId, client ? client.name : `Client #${clientId}`);
  });

  document.getElementById("dismiss-key-btn").addEventListener("click", clearIssuedKey);

  document.getElementById("copy-key-btn").addEventListener("click", async () => {
    if (!state.issuedKey) return;
    const btn = document.getElementById("copy-key-btn");
    try {
      await navigator.clipboard.writeText(state.issuedKey);
      btn.textContent = "Copied";
    } catch {
      btn.textContent = "Select and copy";
    }
  });
}

async function init() {
  wireEvents();
  try {
    const session = await apiRequest("/admin/api/session");
    if (!session.configured) {
      show(document.getElementById("login-disabled"), true);
      document.getElementById("admin-token-input").disabled = true;
      document.getElementById("login-submit").disabled = true;
      showView("login");
      return;
    }
    if (session.authenticated) {
      state.csrfToken = session.csrf_token;
      showView("app");
      setActiveTab("overview");
      await refreshData();
      return;
    }
    showView("login");
  } catch (err) {
    showLoginError(err.message);
    showView("login");
  }
}

init();
