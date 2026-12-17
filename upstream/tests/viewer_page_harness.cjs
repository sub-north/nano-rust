// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use strict";
// The review page's own scripts, run without a browser.
//
// viewer.js is the page: it reads the payload, decides what the page shows and writes it into the
// document. Its helpers (planner.js, understanding-graph.js, ...) are tested on their own, but what
// the page does with them was only seen in a browser, and the browser checks are not part of CI.
// So a switch inside viewer.js could go off without a failing test: the relationship view, its
// summary and the submit gate were all behind one comparison with a provider's name.
//
// openPage(payload, options) loads the scripts in the order the page loads them
// (viewer.render_page; a test holds SCRIPTS to that list) into a context of their own, over a
// stand-in for the document: the page's own markup (viewer.html) as a tree of elements that keep
// what a test asks about (children, text, attributes, whether an element is hidden or disabled).
// It lays nothing out and applies no style sheet. So "the page shows it" means that the script
// removed the ``hidden`` the markup began with, and no more: an element inside a closed <details>,
// or one that a style sheet hides (report.css does on a report page), still counts as shown here.
// A page that could not be displayed says so in its notice and goes on; the harness lists that
// under ``errors``.
//
// ``options.framed`` opens the page inside another one's frame, as the run page's stage 02 holds it.
// ``options.location`` is where the page is open: nothing (a page opened from a file) by default;
// a review on its owner's machine is {hostname: "127.0.0.1", protocol: "http:"}. ``options.fetch``
// answers the page's requests (a function of the URL that returns {status, body}); without it every
// request is answered 404, which is what a route that does not exist gives.
//
// Run as a program, it reads a payload from standard input and prints summary() of the page, so a
// Python test can show a page what the public projection really produced. ``--framed`` as its first
// argument opens the page framed; the other arguments are capabilities to inspect.
const fs = require("node:fs"), path = require("node:path"), vm = require("node:vm"), crypto = require("node:crypto");
const ASSETS = path.join(__dirname, "..", "src", "nanolize", "assets");
// The order of viewer.render_page: the planner, the tree scripts, then the page.
const SCRIPTS = ["planner.js", "tree-layout.js", "function-tree.js", "progressive-graph.js", "semantic-zoom.js",
  "understanding-graph.js", "wordmark.js", "execution.js", "viewer.js"];
const VOID = new Set(["meta", "input", "br", "hr", "img", "link"]);

// One part of a selector between spaces: a tag, classes, an id, attributes, and ":last-child". Anything
// else (another pseudo-class, a child combinator) is refused aloud: a selector that silently found nothing
// would leave the branch behind it untested without anyone knowing.
function compound(text) {
  const parts = /^([a-zA-Z][\w-]*)?((?:\.[\w-]+|#[\w-]+|\[[\w-]+(?:="[^"]*")?\])*)(:last-child)?$/.exec(text);
  if (!parts || !text) throw new Error("The page asks for a selector this stand-in does not know: " + JSON.stringify(text));
  const tests = [];
  if (parts[1]) tests.push(node => node.tagName === parts[1].toUpperCase());
  for (const [, kind, name, value] of parts[2].matchAll(/([.#\[])([\w-]+)(?:="([^"]*)")?\]?/g)) {
    if (kind === ".") tests.push(node => node.classNames.has(name));
    else if (kind === "#") tests.push(node => node.getAttribute("id") === name);
    else tests.push(node => node.getAttribute(name) !== null && (value === undefined || node.getAttribute(name) === value));
  }
  if (parts[3]) tests.push(node => Boolean(node.parent) && node.parent.elements[node.parent.elements.length - 1] === node);
  return node => tests.every(test => test(node));
}

class Element {
  constructor(tag) {
    this.tagName = String(tag).toUpperCase(); this.children = []; this.parent = null; this.attributes = {};
    this.dataset = {}; this.listeners = {}; this.hidden = false; this.disabled = false; this.value = "";
    this.own = ""; this.style = {setProperty() {}}; this.scrollLeft = 0; this.scrollTop = 0;
    this.clientWidth = 1200; this.clientHeight = 800; this.checked = false; this.indeterminate = false;
    const names = new Set();
    this.classList = {add: (...values) => values.forEach(value => names.add(value)), remove: (...values) => values.forEach(value => names.delete(value)),
      contains: value => names.has(value), toggle: (value, on = !names.has(value)) => { if (on) names.add(value); else names.delete(value); return on; }};
    this.classNames = names;
  }
  get textContent() { return this.own + this.children.map(child => child.textContent).join(""); }
  set textContent(value) { this.own = String(value); this.children = []; }
  get className() { return [...this.classNames].join(" "); }
  set className(value) { this.classNames.clear(); String(value).split(/\s+/).filter(Boolean).forEach(name => this.classNames.add(name)); }
  get elements() { return this.children.filter(child => child.tagName !== "#TEXT"); }
  get firstElementChild() { return this.elements[0] || null; }
  get nextElementSibling() {
    const siblings = this.parent ? this.parent.elements : [];
    return siblings[siblings.indexOf(this) + 1] || null;
  }
  adopt(items) {
    return items.map(item => {
      const node = item instanceof Element ? item : Object.assign(new Element("#text"), {own: String(item?.own ?? item)});
      if (node.parent) node.parent.children = node.parent.children.filter(child => child !== node);
      node.parent = this;
      return node;
    });
  }
  append(...items) { this.children.push(...this.adopt(items)); }
  replaceChildren(...items) { this.children = []; this.own = ""; this.append(...items); }
  before(...items) {
    if (!this.parent) return;
    const nodes = this.parent.adopt(items);
    this.parent.children.splice(this.parent.children.indexOf(this), 0, ...nodes);
  }
  after(...items) {
    if (!this.parent) return;
    const nodes = this.parent.adopt(items);
    this.parent.children.splice(this.parent.children.indexOf(this) + 1, 0, ...nodes);
  }
  remove() { if (this.parent) this.parent.children = this.parent.children.filter(child => child !== this); this.parent = null; }
  setAttribute(name, value) {
    this.attributes[name] = String(value);
    if (name === "class") this.className = value;
    if (name === "hidden" || name === "disabled") this[name] = true;
    if (name.startsWith("data-")) this.dataset[name.slice(5).replace(/-(\w)/g, (_, letter) => letter.toUpperCase())] = String(value);
  }
  getAttribute(name) { return Object.hasOwn(this.attributes, name) ? this.attributes[name] : null; }
  addEventListener(type, listener) { (this.listeners[type] ||= []).push(listener); }
  dispatch(type, event = {}) { for (const listener of this.listeners[type] || []) listener({target: this, preventDefault() {}, ...event}); }
  descendants(found = []) {
    for (const child of this.elements) { found.push(child); child.descendants(found); }
    return found;
  }
  // The selectors the page's scripts use: compounds of a tag, classes, an id and attributes, joined by
  // spaces (a descendant) and by commas (either).
  querySelectorAll(selector) {
    const found = new Set();
    for (const alternative of String(selector).split(",")) {
      const chain = alternative.trim().split(/\s+/).map(compound);
      const last = chain.pop();
      for (const node of this.descendants()) {
        if (!last(node)) continue;
        let cursor = node.parent, left = chain.length - 1;
        for (; cursor && cursor !== this.parent && left >= 0; cursor = cursor.parent) if (chain[left](cursor)) left--;
        if (left < 0) found.add(node);
      }
    }
    return this.descendants().filter(node => found.has(node));  // in the order of the document
  }
  querySelector(selector) { return this.querySelectorAll(selector)[0] || null; }
  closest(selector) {
    const tests = String(selector).split(",").map(part => compound(part.trim()));
    for (let cursor = this; cursor; cursor = cursor.parent) if (tests.some(test => test(cursor))) return cursor;
    return null;
  }
  getBoundingClientRect() { return {left: 0, top: 0, right: 0, bottom: 0, width: 0, height: 0, x: 0, y: 0}; }
  focus() {} click() { this.dispatch("click"); } scrollIntoView() {}
  hasPointerCapture() { return false; } setPointerCapture() {} releasePointerCapture() {}
}

// viewer.html as a tree: its elements with their attributes and the text between them.
function markup() {
  const root = new Element("#document"), open = [root];
  const text = value => value.replaceAll("&amp;", "&").replaceAll("&lt;", "<").replaceAll("&gt;", ">").replaceAll("&quot;", '"');
  const source = fs.readFileSync(path.join(ASSETS, "viewer.html"), "utf8");
  for (const [, closing, name, attributes, selfClosing, between] of
      source.matchAll(/<!doctype[^>]*>|<\/([\w-]+)\s*>|<([\w-]+)((?:"[^"]*"|[^>"])*?)(\/?)>|([^<]+)/gi)) {
    const parent = open[open.length - 1];
    if (closing) { while (open.length > 1 && open.pop().tagName !== closing.toUpperCase()); continue; }
    if (between !== undefined) { if (between.trim()) parent.append(text(between)); continue; }
    if (!name) continue;
    const node = new Element(name);
    for (const [, key, value] of attributes.matchAll(/([\w-]+)(?:="([^"]*)")?/g)) node.setAttribute(key, text(value ?? ""));
    parent.append(node);
    if (!selfClosing && !VOID.has(name.toLowerCase())) open.push(node);
  }
  return root;
}

function openPage(payload, options = {}) {
  const root = markup(), errors = [], requests = [];
  const byId = new Map(root.descendants().filter(node => node.getAttribute("id")).map(node => [node.getAttribute("id"), node]));
  const element = id => {
    if (!byId.has(id)) throw new Error("The page's markup has no element with the id " + id);
    return byId.get(id);
  };
  element("nanolize-data").textContent = JSON.stringify(payload);
  const document = {
    getElementById: id => byId.get(id) || null, body: root.querySelector("body"), activeElement: null, fullscreenElement: null, title: "",
    createElement: tag => new Element(tag), createElementNS: (_, tag) => new Element(tag),
    createTextNode: value => Object.assign(new Element("#text"), {own: String(value)}),
    querySelector: selector => root.querySelector(selector), querySelectorAll: selector => root.querySelectorAll(selector),
    addEventListener() {},
  };
  for (const node of root.descendants()) node.ownerDocument = document;
  // The page's requests: answered by the test, or 404 like a route that does not exist.
  const fetch = async (url, init = {}) => {
    requests.push({url: String(url), method: init.method || "GET"});
    const answer = options.fetch ? await options.fetch(String(url), init) : null;
    const status = answer ? answer.status ?? 200 : 404, body = answer ? answer.body : {error: "Route not found"};
    return {ok: status >= 200 && status < 300, status, json: async () => JSON.parse(JSON.stringify(body))};
  };
  const context = vm.createContext({
    document, console, URLSearchParams, TextEncoder, performance: {now: () => 0}, fetch,
    // What a submission needs of a browser: an identifier for its request.
    crypto: {randomUUID: () => crypto.randomUUID()},
    location: {hash: "", search: "", pathname: "/", hostname: "", protocol: "file:", assign() {}, ...(options.location || {})},
    history: {replaceState() {}},
    matchMedia: () => ({matches: true}), requestAnimationFrame: () => 0, cancelAnimationFrame() {},
    setTimeout: () => 0, clearTimeout() {}, setInterval: () => 0, clearInterval() {},
    ResizeObserver: class { observe() {} }, MutationObserver: class { observe() {} },
  });
  context.window = context;
  context.self = context;
  context.top = options.framed ? {} : context;  // a framed page is not the top window
  context.addEventListener = () => {};
  for (const name of SCRIPTS) vm.runInContext(fs.readFileSync(path.join(ASSETS, name), "utf8"), context, {filename: name});
  const view = context.NanolizeCapabilityView;
  // viewer.js catches what goes wrong while it draws, and writes it into the notice.
  if (element("plan-notice").textContent.startsWith("This plan could not be displayed")) errors.push(element("plan-notice").textContent);
  // The button of the page's own tree/graph switch: what a person clicks.
  const viewButton = mode => root.querySelector('[data-view-mode="' + mode + '"]');
  const card = id => element("capability-tree").querySelectorAll(".node-row").find(row => row.dataset.capabilityId === id);
  // Open every list of places under ``node``, as a person does: a browser tells a <details> that it was opened.
  const openPlaces = node => { for (const places of node.querySelectorAll(".relation-sites")) { places.open = true; places.dispatch("toggle"); } };
  // The inspector as it stands: its blocks by their title.
  const inspected = () => Object.fromEntries(element("detail-content").querySelectorAll(".detail-block").map(block =>
    [block.children[0].textContent, block.children.slice(1).map(child => child.textContent).join("\n")]));
  return {
    view, element, context, viewButton, card, requests,
    text: id => element(id).textContent,
    // What the page asked for has been answered and drawn: its promises have run.
    async settle() { for (let turn = 0; turn < 5; turn++) await new Promise(resolve => setImmediate(resolve)); },
    // Tick or untick a capability on its card, as a person does.
    check(id, on) {
      const box = card(id).querySelector(".node-check");
      box.checked = on; box.dispatch("change");
    },
    // What the page says of a capability once it is inspected, with its lists of places opened unless
    // ``open`` is false; ``inspected`` reads the inspector without inspecting anything.
    inspect(id, open = true) {
      view.inspect(id);
      if (open) openPlaces(element("detail-content"));
      return inspected();
    },
    inspected, openPlaces,
    // The lines the relationship graph draws, as the page describes each of them.
    edges() {
      return element("capability-tree").querySelectorAll(".relationship-edge").map(line => ({
        source: line.dataset.source, target: line.dataset.target, kind: line.dataset.kind,
        evidence: line.dataset.evidence, references: line.dataset.references ? Number(line.dataset.references) : null,
        broken: line.classNames.has("is-broken"), title: line.textContent}));
    },
    showRelationships(mode) {
      const filter = element("relationship-filter");
      filter.value = mode; filter.dispatch("change");
    },
    // The page's own list of what the selection breaks: its sentence, and each row with the places it offers
    // (its lists of places opened unless ``open`` is false), and what it says of rows it does not list.
    scopeReferences(open = true) {
      const section = element("scope-references"), own = section.hidden ? null : section.querySelector(".scope-own");
      if (!own) return {lead: "", rows: [], rest: "", folded: false};
      if (open) openPlaces(own);
      const rest = own.querySelector(".scope-references-rest"), summary = own.children.find(node => node.tagName === "SUMMARY");
      // ``folded``: the list is offered closed under a line of its own (the scope check says the same above it).
      return {heading: own.querySelector("h2").textContent, lead: own.children.find(node => node.tagName === "P" && !node.classNames.size).textContent,
        rest: rest ? rest.textContent : "", folded: own.tagName === "DETAILS", offeredAs: summary ? summary.textContent : "",
        rows: own.querySelectorAll("li").filter(row => row.dataset.source).map(row => ({
          source: row.dataset.source, target: row.dataset.target, ordinary: Number(row.dataset.ordinary),
          text: row.children.filter(child => !child.classNames.has("relation-sites")).map(child => child.textContent).join(""),
          offered: row.querySelectorAll(".relation-sites summary").map(summary => summary.textContent).join(""),
          places: row.querySelectorAll(".relation-sites li").map(place => place.textContent)}))};
    },
    // The scope check as the page shows it: its heading and sentences, each class with what it says, whether
    // it is marked as holding a submission back, and the findings it offers (opened unless ``open`` is false).
    scopeCheck(open = true) {
      const section = element("scope-references"), block = section.hidden ? null : section.querySelector(".scope-check");
      if (!block) return null;
      if (open) openPlaces(block);
      const quiet = block.querySelector(".scope-quiet"), stale = block.querySelector(".scope-check-stale");
      const limit = block.querySelector(".scope-limit");
      return {heading: block.querySelector("h2").textContent,
        lines: block.elements.filter(node => node.tagName === "P" && !node.classNames.size).map(node => node.textContent),
        stale: stale ? stale.textContent : "", quiet: quiet ? quiet.textContent : "", limit: limit ? limit.textContent : "",
        rows: block.querySelectorAll(".scope-classes li").filter(row => row.dataset.class).map(row => ({
          name: row.dataset.class,
          text: row.children.filter(child => !child.classNames.has("relation-sites")).map(child => child.textContent).join(""),
          blocking: row.querySelectorAll(".is-blocking").length > 0,
          offered: row.querySelectorAll(".scope-findings summary").map(summary => summary.textContent).join(""),
          findings: row.querySelectorAll(".scope-finding").map(finding => finding.textContent)}))};
    },
    summary() {
      const before = view.viewMode();
      if (!errors.length) viewButton("graph").click();  // a page that was not drawn has nothing to switch
      const submit = element("submit-button"), details = root.querySelector("#detail-toggle");
      return {errors, graphControlsShown: !element("understanding-controls").hidden,
        // The button a framed review opens on (null on a page that shows everything): what it reads, and
        // whether it is marked as having something behind it.
        details: details ? {text: details.textContent, title: details.title || "", marked: details.classNames.has("has-notes")} : null,
        viewModeBefore: before, viewModeAfterSwitch: view.viewMode(),
        summaryShown: !element("understanding-summary").hidden && element("understanding-summary").children.length > 0,
        summaryText: element("understanding-summary").textContent, notice: element("plan-notice").textContent,
        notes: element("limitations-panel").hidden ? [] : element("limitations-list").children.map(note => note.textContent),
        submit: {disabled: submit.disabled, text: submit.textContent}, execution: element("execution-panel").textContent};
    },
  };
}

module.exports = {openPage, Element, SCRIPTS};

if (require.main === module) {
  const framed = process.argv[2] === "--framed", inspect = process.argv.slice(framed ? 3 : 2);
  const page = openPage(JSON.parse(fs.readFileSync(0, "utf8")), {framed});
  const result = page.summary();
  page.showRelationships("all");
  result.edges = page.edges();
  result.inspected = Object.fromEntries(inspect.map(id => [id, page.inspect(id)]));
  process.stdout.write(JSON.stringify(result));
}
