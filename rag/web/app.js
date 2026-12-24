"use strict";
const $ = selector => document.querySelector(selector);
const selected = new Set();
const directions = {best_response:"Лучший ответ", nash:"Нэш", pareto:"Парето", undefined:"Нейтрально"};
const strategyNames = {
  equal:"Симметрично", different:"Асимметрично", neutral:"Нейтрально",
  response:"Лучший ответ (BR)", nash:"Равновесие Нэша"
};
const percent = value => (value * 100).toLocaleString("ru", {maximumFractionDigits:1}) + "%";
let tableRequest = 0;
const limit = 12;
let docs = [], running = false, requestId = 0, page = 1, timer, answerRequest = 0;
const plural = (n, forms) => n + " " + forms[new Intl.PluralRules("ru").select(n)];
const answers = n => plural(n, {one:"ответ", few:"ответа", many:"ответов"});
const chunks = n => plural(n, {one:"чанк", few:"чанка", many:"чанков"});

async function api(route, params = {}) {
  const response = await fetch("/api/" + route, {
    method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(params)
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error);
  return data;
}

function notify(id, message, error = false) {
  $(id).textContent = message;
  $(id).classList.toggle("error", error);
}

function config() {
  return {size: +$("#size").value, overlap: +$("#overlap").value, batch: +$("#batch").value,
          split: $("#split").value, url: $("#url").value};
}

async function checkModel() {
  const btn = $("#model");
  btn.className = "plain";
  try {
    const data = await api("model", {url: config().url});
    if (!data.online) throw Error("Модель не найдена на сервере");
    btn.classList.add("good");
    btn.title = "Модель доступна. Проверить снова";
    btn.querySelector("span").textContent = "EmbeddingGemma 300M QAT";
  } catch (e) {
    btn.classList.add("bad");
    btn.title = e.message;
    btn.querySelector("span").textContent = "Модель недоступна";
  }
}
$("#model").onclick = checkModel;
$("#url").onchange = checkModel;

function updateSelection() {
  $("#index").disabled = running || !selected.size;
  $("#index span").textContent = running ? "Векторизация…" : "Векторизовать" +
      (docs.length > 1 ? " (" + selected.size + ")" : "");
  $("#all").hidden = docs.length < 2;
  $("#all").textContent = selected.size === docs.length ? "Снять выбор" : "Выбрать все";
  const chosen = docs.find(doc => doc.id === +$("#classificationDoc").value);
  $("#classify").disabled = running || !chosen || ($("#method").value === "classify" && !chosen.chunks);
  $("#showClassification").disabled = !chosen;
}

function displayName(id, name) {
  return name + (docs.filter(d => d.name === name).length > 1 ? " · #" + id : "");
}

function renderFiles() {
  const filter = $("#filter"), old = filter.value;
  filter.replaceChildren(new Option("Все опросники", 0));
  $("#fileCount").textContent = docs.length;
  $("#filesList").replaceChildren();
  for (const doc of docs) {
    const label = document.createElement("label");
    label.className = "doc";
    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.checked = selected.has(doc.id);
    checkbox.onchange = () => {
      if (checkbox.checked) selected.add(doc.id);
      else selected.delete(doc.id);
      updateSelection();
    };
    const text = document.createElement("span");
    text.textContent = displayName(doc.id, doc.name);
    const info = document.createElement("span");
    info.className = "hint";
    info.textContent = answers(doc.answers) + " · " + (doc.chunks ? chunks(doc.chunks) : "Без индекса");
    text.append(info);
    label.title = doc.source + "\nУбрано повторов диалога — " + doc.trimmed;
    if (doc.settings) {
      const cfg = JSON.parse(doc.settings);
      label.title += "\nРазмер " + cfg.size + ", перекрытие " + cfg.overlap + ", размерность " + doc.dimension;
    }
    label.append(checkbox, text);
    $("#filesList").append(label);
    filter.add(new Option(displayName(doc.id, doc.name), doc.id));
  }
  filter.value = old;
  if (!filter.value) filter.value = "0";
  const classificationDoc = $("#classificationDoc");
  const previous = classificationDoc.value;
  classificationDoc.replaceChildren(...docs.map(doc => new Option(displayName(doc.id, doc.name), doc.id)));
  if (docs.some(doc => doc.id === +previous)) classificationDoc.value = previous;
  updateSelection();
}

$("#all").onclick = () => {
  if (selected.size === docs.length) selected.clear();
  else docs.forEach(d => selected.add(d.id));
  renderFiles();
};

async function sync(first = false) {
  clearTimeout(timer);
  try {
    const state = await api("state");
    docs = state.documents;
    const job = state.job;
    const finished = running && !job.running;
    running = job.running;
    if (first) {
      const last = docs.find(d => d.settings);
      const cfg = last ? JSON.parse(last.settings) : state.defaults;
      for (const key in state.defaults) $("#" + key).value = cfg[key];
      $("#modelId").textContent = state.model;
      $("#basisThreshold").value = state.basis_threshold;
      $("#strategyThreshold").value = state.strategy_threshold;
      $("#strategyGap").value = state.strategy_gap;
      docs.filter(d => !d.chunks || docs.length === 1).forEach(d => selected.add(d.id));
      checkModel();
      readAnswer();
    }
    if (first || !running || docs.length !== $("#filesList").children.length) renderFiles();
    updateSelection();
    const progress = $("#progress");
    progress.hidden = !running;
    if (running) {
      progress.max = job.total || 1;
      progress.value = job.done;
      notify("#job", job.current + "/" + job.count + " · " + job.name + " · " + job.done + " из " + job.total);
      timer = setTimeout(() => sync(), 500);
    } else if (finished || job.errors.length) {
      const complete = job.operation === "index" ? "Векторизация завершена." : "Классификация завершена.";
      notify("#job", job.errors.length ? job.errors.join("\n") : complete, !!job.errors.length);
    }
    if (first || finished) search(1);
    if (finished && !$("#classification").hidden) showClassification();
  } catch (e) {
    notify("#job", e.message, true);
    if (running) timer = setTimeout(() => sync(first), 2000);
  }
}

async function upload(files) {
  if (!files.length || $("#upload").disabled) return;
  $("#upload").disabled = true;
  const errors = [], added = [];
  let duplicates = 0;
  for (const file of files) {
    notify("#uploadNote", "Загрузка " + file.name + "…");
    try {
      if (!/\.json$/i.test(file.name) || file.size > 30 * 1024 ** 2)
        throw Error("Нужен JSON до 30 МБ.");
      const content = new TextDecoder("utf-8", {fatal:true}).decode(await file.arrayBuffer());
      const result = await api("upload", {name:file.name, content});
      added.push(result.id);
      if (result.duplicate) duplicates++;
    } catch (e) { errors.push(file.name + " — " + e.message); }
  }
  if (added.length) {
    selected.clear();
    added.forEach(id => selected.add(id));
    await sync();
    renderFiles();
    if (!running) notify("#job", "");
  }
  if (duplicates) errors.push("Уже в списке — " + duplicates);
  notify("#uploadNote", errors.join("\n"), added.length < files.length);
  $("#upload").disabled = false;
  $("#files").value = "";
}
$("#upload").onclick = () => $("#files").click();
$("#files").onchange = e => upload(Array.from(e.target.files));
$("#upload").ondragover = e => { e.preventDefault(); $("#upload").classList.add("drag"); };
$("#upload").ondragleave = () => $("#upload").classList.remove("drag");
$("#upload").ondrop = e => {
  e.preventDefault();
  $("#upload").classList.remove("drag");
  upload(Array.from(e.dataTransfer.files));
};

$("#params").onsubmit = async e => {
  e.preventDefault();
  $("#index").disabled = true;
  try {
    await api("index", {...config(), ids:[...selected]});
    running = true;
    await sync();
    checkModel();
  } catch (err) {
    notify("#job", err.message, true);
    updateSelection();
  }
};

function highlight(node, text, terms) {
  node.replaceChildren();
  if (!terms.length) { node.textContent = text; return; }
  const pattern = terms.map(t => t.replace(/[.*+?^$(){}|[\]\\]/g, "\\$&")).join("|");
  let pos = 0;
  for (const match of text.matchAll(new RegExp(pattern, "giu"))) {
    const mark = document.createElement("mark");
    mark.textContent = match[0];
    node.append(text.slice(pos, match.index), mark);
    pos = match.index + match[0].length;
  }
  node.append(text.slice(pos));
}

function card(item, terms) {
  const el = $("#card").content.firstElementChild.cloneNode(true);
  el.querySelector("strong").textContent = "Ответ " + item.label;
  el.querySelector(".file").textContent = displayName(item.doc, item.name);
  el.querySelector(".number").textContent = "Чанк " + item.num + " · " + (item.stop - item.start) + " зн.";
  if (item.score !== null) el.querySelector(".score").textContent = "cos " + item.score.toFixed(3);
  if (item.strategy && $("#method").value === "strategies") {
    const badge = document.createElement("span");
    badge.className = "score";
    badge.textContent = "Ответ целиком · " + strategyNames[item.strategy.symmetry] + " · " +
      strategyNames[item.strategy.reasoning];
    el.querySelector(".meta").append(badge);
  } else if (item.basis && $("#method").value === "classify") {
    for (const [key, name] of Object.entries(directions)) {
      if (!item.basis[key]) continue;
      const badge = document.createElement("span");
      badge.className = "score";
      badge.textContent = name + " · " + percent(item.basis[key]);
      el.querySelector(".meta").append(badge);
    }
  }
  el.querySelector("a").href = "#answer/" + [item.answer, item.start, item.stop].join("/");
  const expand = el.querySelector(".expand");
  const text = item.body.trim();
  const found = terms.length ? text.toLowerCase().indexOf(terms[0].toLowerCase()) : 0;
  let start = Math.max(0, Math.min(found - 100, text.length - 350));
  let end = start + 350;
  // Keep the search hit in view and avoid cutting a word in the preview.
  if (start && /\S/.test(text[start - 1])) {
    const gap = text.slice(start, start + 36).search(/\s/);
    if (gap >= 0) start += gap;
  }
  if (end < text.length) {
    const gap = text.slice(end, end + 36).search(/\s/);
    if (gap >= 0) end += gap;
  }
  const preview = (start ? "… " : "") + text.slice(start, end).trim() + (end < text.length ? " …" : "");
  let full = text.length <= 400;
  function show() {
    highlight(el.querySelector(".extract"), full ? text : preview, terms);
    expand.textContent = full ? "Свернуть" : "Весь чанк";
    expand.disabled = text.length <= 400;
    if (expand.disabled) expand.textContent = "";
  }
  expand.onclick = () => { full = !full; show(); };
  show();
  return el;
}

async function search(number) {
  const id = ++requestId;
  const query = $("#query").value.trim(), mode = $("#search").elements.mode.value;
  const terms = !query || mode === "semantic" ? [] : mode === "phrase" ? [query] : query.split(/\s+/);
  const list = $("#results");
  list.className = "empty";
  list.textContent = "Поиск…";
  $("nav").hidden = true;
  try {
    const min_similarity = mode === "semantic" ? $("#minSimilarity").valueAsNumber : -1;
    const result = await api("search", {query, mode, min_similarity, doc:+$("#filter").value,
                                        page:number, limit, url:config().url});
    if (id !== requestId) return;
    page = number;
    $("#count").textContent = result.total;
    if (!result.total) {
      list.textContent = query ? "Совпадений нет. Измените запрос или фильтр." :
        !docs.length ? "Загрузите JSON и векторизуйте ответы." : "Векторизуйте выбранные опросники.";
      return;
    }
    list.className = "";
    list.replaceChildren(...result.items.map(item => card(item, terms)));
    const pages = Math.ceil(result.total / limit);
    $("nav").hidden = pages <= 1;
    $("#prev").disabled = page === 1;
    $("#next").disabled = page === pages;
    $("#page").textContent = page + " из " + pages;
  } catch (e) {
    if (id !== requestId) return;
    $("#count").textContent = "—";
    notify("#results", e.message, true);
  }
}
$("#search").onsubmit = e => { e.preventDefault(); search(1); };
$("#filter").onchange = () => search(1);
$("#query").oninput = () => { if (!$("#query").value) search(1); };
$(".modes").onchange = () => {
  const semantic = $("#search").elements.mode.value === "semantic";
  $("#similarityField").hidden = !semantic;
  $("#minSimilarity").disabled = !semantic;
  if (semantic && !$("#minSimilarity").reportValidity()) return;
  $("#query").placeholder = {words:"Введите ключевые слова", phrase:"Введите точную фразу",
    semantic:"Опишите, что хотите найти"}[$("#search").elements.mode.value];
  search(1);
};
for (const [id, delta] of [["#next", 1], ["#prev", -1]]) {
  $(id).onclick = () => { search(page + delta); $("main").scrollIntoView(); };
}

function chunkLink(answer, chunk, label) {
  const link = document.createElement("a");
  link.href = "#answer/" + [answer.id, chunk.start, chunk.stop].join("/");
  link.textContent = label;
  return link;
}

function strategyTable(data) {
  const tbody = $("#strategyRows");
  tbody.replaceChildren();
  const done = data.answers.filter(a => a.result).length;
  const params = data.answers.find(a => a.result)?.result;
  const model = params ? " · " + data.model + " · Порог " + params.threshold + " · Отрыв " + params.min_gap : " · Запустите классификацию";
  notify("#classificationSummary", data.name + " · Обработано " + done + " из " + data.answers.length + model);
  for (const answer of data.answers) {
    const row = tbody.insertRow();
    const title = row.insertCell();
    title.title = answer.question;
    title.append(chunkLink(answer, {start:0, stop:answer.size}, answer.label));
    const result = answer.result;
    if (!result) {
      const cell = row.insertCell();
      cell.colSpan = 3;
      cell.textContent = "Ожидает классификации";
      continue;
    }
    const details = document.createElement("details");
    const summary = document.createElement("summary");
    summary.textContent = "Сравнить";
    details.append(summary);
    for (const [axis, title] of [["symmetry", "Ходы"], ["reasoning", "Рассуждение"]]) {
      const d = result.axes[axis];
      const cell = row.insertCell();
      const stats = document.createElement("small");
      const why = {weak:"Ниже порога", close:"Малый отрыв", nearest:"Ближайший эталон"};
      stats.textContent = d.scores[d.nearest].toFixed(4) + " · Δ " + d.gap.toFixed(4) +
        " · " + why[d.reason];
      cell.append(chunkLink(answer, d.fragment, strategyNames[d.label]), stats);
      const group = document.createElement("div");
      const heading = document.createElement("strong");
      heading.textContent = title;
      group.append(heading);
      for (const [key, value] of Object.entries(d.scores).sort((a,b) => b[1]-a[1])) {
        group.append(document.createElement("br"), strategyNames[key] + " " + value.toFixed(5));
      }
      details.append(group);
    }
    row.insertCell().append(details);
  }
}

async function showClassification() {
  const serial = ++tableRequest;
  const doc = +$("#classificationDoc").value;
  if (!doc) return;
  $("#searchView").hidden = true;
  $("#classification").hidden = false;
  const byAnswer = $("#method").value === "strategies";
  $("#strategyView").hidden = !byAnswer;
  $("#embeddingView").hidden = byAnswer;
  $("#strategyRows").replaceChildren();
  const tbody = $("#classificationRows");
  tbody.replaceChildren();
  notify("#classificationSummary", "Загрузка таблицы…");
  try {
    const data = await api(byAnswer ? "strategy-table" : "classification", {doc});
    if (serial !== tableRequest || doc !== +$("#classificationDoc").value) return;
    if (byAnswer) return strategyTable(data);
    const classified = data.answers.filter(answer => answer.basis).length;
    const applied = data.threshold != null ? " · Применённый порог " + data.threshold :
      " · Нажмите «Классифицировать ответы»";
    notify("#classificationSummary", data.name + " · Обработано " + classified + " из " + data.answers.length + applied);
    for (const answer of data.answers) {
      const row = tbody.insertRow();
      const title = row.insertCell();
      title.textContent = answer.label;
      title.title = answer.question;
      if (answer.chunks.length) {
        title.replaceChildren(chunkLink(answer, answer.chunks[0], answer.label));
      }
      for (const key of Object.keys(directions)) {
        const cell = row.insertCell();
        if (!answer.basis?.[key]) {
          cell.textContent = answer.basis ? "0%" : "—";
          continue;
        }
        const details = document.createElement("details");
        const summary = document.createElement("summary");
        summary.textContent = percent(answer.basis[key]);
        details.append(summary);
        for (const chunk of answer.chunks) {
          if (!chunk.basis[key]) continue;
          const scores = Object.entries(chunk.scores);
          const value = key === "undefined" ? Math.max(...Object.values(chunk.scores)) : chunk.scores[key];
          const prefix = key === "undefined" ? "макс. " : "";
          const link = chunkLink(answer, chunk, "№" + chunk.num + " · " + prefix + value.toFixed(5));
          link.title = scores.map(([k,v]) => directions[k] + " " + v.toFixed(6)).join("\n");
          details.append(link);
        }
        cell.append(details);
      }
    }
  } catch (err) {
    notify("#classificationSummary", err.message, true);
  }
}

$("#showClassification").onclick = showClassification;
$("#method").onchange = () => {
  const byAnswer = $("#method").value === "strategies";
  $("#strategyOptions").hidden = !byAnswer;
  $("#embeddingOptions").hidden = byAnswer;
  updateSelection();
  if (!$("#classification").hidden) showClassification();
  search(1);
};
$("#classificationDoc").onchange = () => {
  updateSelection();
  if (!$("#classification").hidden) showClassification();
};
$("#backToSearch").onclick = () => {
  $("#classification").hidden = true;
  $("#searchView").hidden = false;
};
$("#classify").onclick = async () => {
  const method = $("#method").value;
  const byAnswer = method === "strategies";
  const fields = byAnswer ? ["#strategyThreshold", "#strategyGap"] : ["#basisThreshold"];
  if (!fields.every(id => $(id).reportValidity())) return;
  $("#classify").disabled = true;
  try {
    const options = byAnswer ? {
      threshold:$("#strategyThreshold").valueAsNumber, min_gap:$("#strategyGap").valueAsNumber
    } : {threshold:$("#basisThreshold").valueAsNumber};
    await api(method, {url: config().url, ids: [+$("#classificationDoc").value], ...options});
    running = true;
    await sync();
    if (running || !$("#job").classList.contains("error")) await showClassification();
  } catch (err) {
    notify("#job", err.message, true);
    updateSelection();
  }
};

const dialog = $("dialog");
async function readAnswer() {
  const serial = ++answerRequest;
  const match = location.hash.match(/^#answer\/(\d+)\/(\d+)\/(\d+)$/);
  if (!match) { dialog.close(); return; }
  try {
    const row = await api("answer", {answer:+match[1]});
    if (serial !== answerRequest) return;
    const start = +match[2], stop = +match[3];
    const chars = Array.from(row.body);
    $("#answerTitle").textContent = "Ответ " + row.label;
    $("#location").textContent = displayName(row.doc, row.name) + " · items[" + row.pos + "] · " +
        (start + 1) + "–" + stop + " из " + chars.length + " зн.";
    $("#question").textContent = row.question;
    const selection = document.createElement("mark");
    selection.id = "selection";
    selection.textContent = chars.slice(start, stop).join("");
    $("#full").replaceChildren(chars.slice(0,start).join(""), selection, chars.slice(stop).join(""));
    if (!dialog.open) dialog.showModal();
    const reader = $("#reader");
    reader.scrollTop = 0;
    if (start && selection.getBoundingClientRect().top > reader.getBoundingClientRect().top + reader.clientHeight / 2)
      reader.scrollTop = selection.getBoundingClientRect().top - reader.getBoundingClientRect().top - 70;
  } catch (e) { notify("#job", e.message, true); }
}
$("#dismiss").onclick = () => dialog.close();
dialog.onclose = () => {
  if (location.hash.startsWith("#answer/")) history.replaceState(null, "", location.pathname);
};
window.onhashchange = readAnswer;
sync(true);
