// The page's behavior: contents menu, copy buttons, program tabs, chart tooltips and the trial explorer.
// The trials come from trials.js (window.RUNS), which build.py writes from the runs' logs.

const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
document.documentElement.classList.add("js");

// -- contents menu and the button back to the top

const menu = $("#contents");
const menuButton = $(".more-works-btn");
function openMenu(open) {
  menu.classList.toggle("show", open);
  menuButton.classList.toggle("active", open);
  menuButton.setAttribute("aria-expanded", open);
}
menuButton.addEventListener("click", () => openMenu(!menu.classList.contains("show")));
menu.addEventListener("click", (e) => e.target.closest("a") && openMenu(false));
document.addEventListener("click", (e) => e.target.closest(".more-works-container") || openMenu(false));
document.addEventListener("keydown", (e) => e.key === "Escape" && openMenu(false));

const up = $(".scroll-to-top");
up.addEventListener("click", () => window.scrollTo({ top: 0 }));
addEventListener("scroll", () => up.classList.toggle("visible", scrollY > 600), { passive: true });

// -- copy buttons: data-copy is the selector of what they copy

for (const button of $$("[data-copy]")) {
  const label = $("span", button);
  const before = label.textContent;
  button.addEventListener("click", async () => {
    // data-gap: the line breaks after a part of the prompt, which the page does not show
    const text = $$(button.dataset.copy).map((el) => el.textContent + "\n".repeat(el.dataset.gap ?? 0)).join("");
    try {
      await navigator.clipboard.writeText(text);
      label.textContent = "Copied";
    } catch {
      label.textContent = "Could not copy";
    }
    setTimeout(() => (label.textContent = before), 2000);
  });
}

// -- program tabs (without this script all six programs show, one after the other)

const tabs = $$("[role=tab]");
function pickTab(tab) {
  for (const t of tabs) {
    t.setAttribute("aria-selected", t === tab);
    t.tabIndex = t === tab ? 0 : -1;
    $("#" + t.getAttribute("aria-controls")).hidden = t !== tab;
  }
}
tabs.forEach((tab, i) => {
  tab.addEventListener("click", () => pickTab(tab));
  tab.addEventListener("keydown", (e) => {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
    if (!step) return;
    const next = tabs[(i + step + tabs.length) % tabs.length];
    pickTab(next);
    next.focus();
  });
});
pickTab(tabs[0]);

// -- chart tooltips

const tip = $("#tip");
document.addEventListener("pointerover", (e) => {
  const mark = e.target.closest?.("[data-tip]");
  tip.hidden = !mark;
  if (!mark) return;
  tip.textContent = mark.dataset.tip;
  const at = ($("i", mark) || mark).getBoundingClientRect();
  const box = tip.getBoundingClientRect();
  tip.style.left = Math.min(Math.max(8, at.left + at.width / 2 - box.width / 2), innerWidth - box.width - 8) + "px";
  tip.style.top = (at.top - box.height - 8 > 0 ? at.top - box.height - 8 : at.bottom + 8) + "px";
});
addEventListener("scroll", () => (tip.hidden = true), { passive: true });

// -- trial explorer: two videos of one layout, on one simulated clock

const { limit, say, trials } = window.RUNS;
const videos = { d: $("#video-d"), c: $("#video-c") };
const seek = $("#seek");
const play = $("#play");
const speed = $("#speed");
let playing = false;

const ends = () => Object.values(videos).map((v) => (Number.isFinite(v.duration) ? v.duration : 0));
const leader = () => (ends()[0] >= ends()[1] ? videos.d : videos.c);

function clock() {
  const now = leader().currentTime;
  seek.max = Math.max(...ends()) || seek.max;
  seek.value = now;
  $("#clock").textContent = `${now.toFixed(0)} s of ${Number(seek.max).toFixed(0)} s`;
}

function setPlaying(on) {
  playing = on;
  play.textContent = on ? "Pause" : "Play";
  for (const v of Object.values(videos)) {
    v.playbackRate = Number(speed.value);
    if (on && !(v.currentTime >= v.duration - 0.05)) v.play().catch(() => {});
    else v.pause();
  }
  if (on) requestAnimationFrame(tick);
}

function tick() {
  if (!playing) return;
  const lead = leader();
  for (const v of Object.values(videos)) {
    const drift = Math.abs(v.currentTime - lead.currentTime);
    if (v !== lead && !v.ended && lead.currentTime < v.duration && drift > 0.2 * v.playbackRate) {
      v.currentTime = lead.currentTime;
    }
  }
  clock();
  if (lead.ended) setPlaying(false);
  else requestAnimationFrame(tick);
}

function moveTo(seconds) {
  for (const v of Object.values(videos)) {
    if (Number.isFinite(v.duration)) v.currentTime = Math.min(seconds, v.duration);
  }
}

function about(who, trial, task) {
  const result = trial.ok ? `Solved in ${trial.s.toFixed(1)} s.` : "Not solved.";
  const more = [];
  if (!trial.ok) more.push(`Score ${trial.score}.`);
  if (trial.cause) more.push(`Cause: ${trial.cause.toLowerCase()}.`);
  if (trial.end === "error") more.push("The program stopped with an error.");
  if (!trial.ok && trial.end === "running") more.push(`The program was still running at the ${limit[task]} s limit.`);
  if (trial.requests) more.push(`${trial.requests} requests.`);
  return [Object.assign(document.createElement("strong"), { textContent: `${who}: ${result}` }), " " + more.join(" ")];
}

function show(key) {
  const [task, layout] = key.split("-");
  const trial = trials[key];
  setPlaying(false);
  for (const cell of $$(".outcomes [data-trial]")) cell.setAttribute("aria-pressed", cell.dataset.trial === key);
  $("#trial-name").textContent = `${task}, layout ${layout}`;
  $("#trial-say").textContent = say[task];
  for (const [k, v] of Object.entries(videos)) {
    v.src = `static/videos/trials/${key}-${k}.mp4`;
    v.load();
  }
  $("#about-d").replaceChildren(...about("Dream-1", trial.d, task));
  $("#about-c").replaceChildren(...about("CaP", trial.c, task));
  $("#calls").replaceChildren(
    ...trial.c.calls.map(([name, args, result, there, wrong], i) => {
      const row = document.createElement("tr");
      row.className = wrong ? "wrong" : "";
      const call = Object.assign(document.createElement("code"), { textContent: `${name}(${args})` });
      for (const cell of [i + 1, call, result, there]) {
        const td = document.createElement("td");
        td.append(cell);
        row.append(td);
      }
      return row;
    }),
  );
  $(".calls").scrollTop = 0;
  const wrong = trial.c.calls.filter((c) => c[4]).length;
  const n = trial.c.calls.length;
  $("#calls-note").textContent =
    `${n} call${n === 1 ? "" : "s"}` +
    (wrong ? `, ${wrong} shaded: another part, no part there or nothing found.` : ".") +
    (n > 1 ? " The log keeps their order but not their times." : "");
}

for (const v of Object.values(videos)) {
  v.addEventListener("loadedmetadata", clock);
  v.addEventListener("seeked", clock);
}
play.addEventListener("click", () => {
  if (!playing && leader().ended) moveTo(0);
  setPlaying(!playing);
});
speed.addEventListener("change", () => setPlaying(playing));
seek.addEventListener("input", () => {
  if (playing) setPlaying(false);
  moveTo(Number(seek.value));
});
document.addEventListener("click", (e) => {
  const pick = e.target.closest("[data-trial]");
  if (!pick) return;
  show(pick.dataset.trial);
  // in one column the videos are below the grid, so go to them
  if (pick.tagName === "BUTTON" && matchMedia("(max-width: 1023px)").matches) $("#trial-name").scrollIntoView();
});
show("T6-1");

// -- the teaser stays still for people who ask for less motion

if (matchMedia("(prefers-reduced-motion: reduce)").matches) {
  $("#teaser").autoplay = false;
  $("#teaser").pause();
}
