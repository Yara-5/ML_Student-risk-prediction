const form = document.getElementById("form");
const $ = id => document.getElementById(id);
let last = null;  // last submitted features + prediction

const pretty = n => n.replace(/_/g, " ").replace(/^./, c => c.toUpperCase());

// How the 21 fields are grouped on screen (order matters)
const GROUPS = [
  ["Student Background & Resources", ["age", "gender", "family_income", "parent_education",
    "school_type", "device_type", "internet_access", "extracurriculars"]],
  ["Academic Performance", ["previous_grade", "attendance", "assignments_completed",
    "practice_tests_taken"]],
  ["Study Habits", ["study_hours", "sleep_hours", "group_study_hours",
    "notes_quality_score", "time_management_score"]],
  ["Personal Wellbeing & Digital Habits", ["motivation_level", "mental_health_score",
    "screen_time", "social_media_hours"]],
];
const LABELS = {attendance: "Attendance (%)"};
const label = n => LABELS[n] || pretty(n);

function field(name, opts) {
  if (opts.numeric.includes(name)) {
    const [lo, hi] = opts.ranges[name];
    return `<label>${label(name)} <span class="range">(${lo}\u2013${hi})</span>` +
      `<input type="number" step="any" min="${lo}" max="${hi}" placeholder="${lo} to ${hi}" name="${name}"></label>`;
  }
  const values = opts.categorical[name];
  if (values.length === 2 && values.includes("Yes") && values.includes("No"))
    return `<div class="radio"><span>${label(name)}</span>` +
      ["Yes", "No"].map((v, i) =>
        `<label class="inline"><input type="radio" name="${name}" value="${v}"> ${v}</label>`
      ).join("") + `</div>`;
  return `<label>${label(name)}<select name="${name}"><option value="">Select…</option>` +
    values.map(v => `<option>${v}</option>`).join("") + `</select></label>`;
}

// Build the form from the server's field list, arranged into the groups above
async function buildForm() {
  let opts;
  try {
    const res = await fetch("/api/options");
    if (!res.ok) throw new Error("server returned " + res.status);
    opts = await res.json();
  } catch (e) {
    $("error").textContent = "Could not load the form (" + e.message + "). Open this page at " +
      "http://localhost:5000 while 'python app.py' is running, and check its terminal for errors.";
    return;
  }
  const all = [...opts.numeric, ...Object.keys(opts.categorical)];
  const placed = new Set(GROUPS.flatMap(g => g[1]));
  const groups = GROUPS.map(([t, f]) => [t, f.filter(n => all.includes(n))]);
  const rest = all.filter(n => !placed.has(n));        // any field not listed above
  if (rest.length) groups.push(["Other", rest]);
  $("fields").innerHTML = groups.map(([title, names]) =>
    `<fieldset><legend>${title}</legend><div class="grid">${names.map(n => field(n, opts)).join("")}</div></fieldset>`
  ).join("");
}

form.addEventListener("submit", async e => {
  e.preventDefault();
  $("error").textContent = ""; $("fbmsg").textContent = "";
  const data = Object.fromEntries(new FormData(form));
  const res = await fetch("/api/predict", {
    method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify(data)
  });
  const out = await res.json();
  if (!res.ok) { $("error").textContent = out.error; return; }
  last = {...data, predicted: out.prediction};
  $("missingnote").textContent = out.missing_fields.length
    ? "Estimated from typical values (left blank): " + out.missing_fields.map(pretty).join(", ")
    : "";
  $("outcome").textContent = "Predicted: " + out.prediction;
  $("outcome").className = out.prediction;
  $("prob").textContent = `Probability of failure: ${(out.probability_fail * 100).toFixed(1)}%`;
  $("barfill").style.width = out.probability_fail * 100 + "%";
  $("result").hidden = false;
});

document.querySelectorAll("[data-outcome]").forEach(btn =>
  btn.addEventListener("click", async () => {
    const res = await fetch("/api/feedback", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({...last, actual_outcome: btn.dataset.outcome})
    });
    const r = await res.json();
    $("fbmsg").textContent = res.ok ? "Thanks — saved for the next retraining."
      : "Could not save feedback: " + r.error;
  }));

buildForm();
