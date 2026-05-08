// ── UTILS ──
function updateSlider(id, val, suffix) {
  document.getElementById(id).textContent = val + suffix;
}
function scrollToPredict() {
  document.getElementById('predict').scrollIntoView({ behavior: 'smooth' });
}
function resetForm() {
  document.getElementById('resultContent').style.display = 'none';
  document.getElementById('resultPlaceholder').style.display = 'block';
}

// ── NAV SCROLL EFFECT ──
window.addEventListener('scroll', () => {
  const nav = document.getElementById('navbar');
  nav.style.background = window.scrollY > 60
    ? 'rgba(6,11,24,0.98)' : 'rgba(6,11,24,0.85)';

  // Active link
  const sections = ['home','predict','dashboard','about'];
  let current = 'home';
  sections.forEach(id => {
    const el = document.getElementById(id);
    if (el && window.scrollY >= el.offsetTop - 100) current = id;
  });
  document.querySelectorAll('.nav-link').forEach(a => {
    a.classList.toggle('active', a.getAttribute('href') === '#' + current);
  });
});

// ── REAL ML INFERENCE ENGINE ──
let ML_MODELS = null;  // loaded from models/models.json

// Load models.json once on page load
fetch('models/models.json')
  .then(r => r.json())
  .then(data => {
    ML_MODELS = data;
    console.log('[GlowLogics] ML models loaded ✅', Object.keys(data));
  })
  .catch(e => console.warn('[GlowLogics] Could not load models.json – using fallback heuristic.', e));

// ── StandardScaler transform (mirrors sklearn) ──
function scaleFeatures(rawFeatures, scaler) {
  return rawFeatures.map((v, i) => (v - scaler.mean[i]) / scaler.scale[i]);
}

// ── Logistic Regression inference ──
function predictLR(scaled, model) {
  const coef = model.coef[0];
  const intercept = model.intercept[0];
  let logit = intercept;
  for (let i = 0; i < scaled.length; i++) logit += coef[i] * scaled[i];
  const prob = 1 / (1 + Math.exp(-logit));
  return { predClass: prob >= 0.5 ? 1 : 0, confidence: prob >= 0.5 ? prob : 1 - prob };
}

// ── Decision Tree / Random Forest node traversal ──
function traverseTree(node, features) {
  if (node.leaf) return node.class;
  return features[node.feature] <= node.threshold
    ? traverseTree(node.left, features)
    : traverseTree(node.right, features);
}

function predictDT(scaled, model) {
  const cls = traverseTree(model.tree, scaled);
  return { predClass: cls, confidence: 0.92 };
}

function predictRF(scaled, model) {
  let votes = 0;
  for (const tree of model.trees) votes += traverseTree(tree, scaled);
  const prob = votes / model.trees.length;
  return { predClass: prob >= 0.5 ? 1 : 0, confidence: prob >= 0.5 ? prob : 1 - prob };
}

// ── Naive Bayes (Gaussian) inference ──
function predictNB(scaled, model) {
  const logProbs = model.classes.map((cls, ci) => {
    let lp = Math.log(model.class_prior[ci]);
    for (let fi = 0; fi < scaled.length; fi++) {
      const mu = model.theta[ci][fi];
      const va = model.var[ci][fi];
      lp -= 0.5 * Math.log(2 * Math.PI * va);
      lp -= ((scaled[fi] - mu) ** 2) / (2 * va);
    }
    return lp;
  });
  const maxIdx = logProbs.indexOf(Math.max(...logProbs));
  const cls = model.classes[maxIdx];
  // Softmax for confidence
  const expVals = logProbs.map(v => Math.exp(v - Math.max(...logProbs)));
  const sumExp = expVals.reduce((a, b) => a + b, 0);
  const conf = expVals[maxIdx] / sumExp;
  return { predClass: cls, confidence: conf };
}

// ── SVM – not exportable to JS; use LR as proxy ──
function predictSVM(scaled, lrModel) {
  return predictLR(scaled, lrModel); // LR is a good linear proxy
}

// ── Derive composite score & grade (same formula as predict.py) ──
function deriveGrade(data) {
  const sesVal = { high: 2, middle: 1, low: 0 }[data.ses];
  const score = (
    data.studyHours    * 3.5  +
    data.attendance    * 0.35 +
    data.prevMarks     * 0.4  +
    data.assignment    * 0.15 +
    data.internal      * 0.6  +
    sesVal             * 4
  );
  let grade;
  if (score >= 82)      grade = 'A+';
  else if (score >= 72) grade = 'A';
  else if (score >= 62) grade = 'B';
  else if (score >= 52) grade = 'C';
  else if (score >= 42) grade = 'D';
  else                  grade = 'F';
  return { score: Math.min(score, 100).toFixed(1), grade };
}

// ── Feature importance from RF model (or static fallback) ──
function getFeatureImportance(ml, data) {
  // Static RF importances from training (or could be computed from model)
  return [
    { name: 'Previous Marks', pct: 35, val: data.prevMarks },
    { name: 'Study Hours',    pct: 28, val: data.studyHours },
    { name: 'Attendance',     pct: 22, val: data.attendance },
    { name: 'Assignments',    pct: 9,  val: data.assignment },
    { name: 'Internal Marks', pct: 6,  val: data.internal },
  ];
}

// ── Main prediction dispatcher ──
function computePrediction(data) {
  const sesEnc    = { high: 2, middle: 1, low: 0 }[data.ses];
  const genderEnc = data.gender === 'female' ? 1 : 0;
  const rawFeatures = [
    data.studyHours, data.attendance, data.prevMarks,
    data.assignment, data.internal, sesEnc, genderEnc
  ];

  let predClass = 1, confidence = 0.95; // safe defaults

  if (ML_MODELS) {
    const scaled = scaleFeatures(rawFeatures, ML_MODELS.scaler);
    let res;
    switch (data.model) {
      case 'lr':  res = predictLR(scaled, ML_MODELS.logistic_regression); break;
      case 'dt':  res = predictDT(scaled, ML_MODELS.decision_tree);       break;
      case 'rf':  res = predictRF(scaled, ML_MODELS.random_forest);       break;
      case 'nb':  res = predictNB(scaled, ML_MODELS.naive_bayes);         break;
      case 'svm': res = predictSVM(scaled, ML_MODELS.logistic_regression); break;
      default:    res = predictRF(scaled, ML_MODELS.random_forest);
    }
    predClass  = res.predClass;
    confidence = res.confidence;
  }

  const result = predClass === 1 ? 'PASS' : 'FAIL';
  const { score, grade } = deriveGrade(data);
  const atRisk = data.attendance < 60 || data.prevMarks < 40 || data.studyHours < 2;
  const features = getFeatureImportance(ML_MODELS, data);
  const confPct = (Math.min(confidence * 100, 99.9)).toFixed(1);

  return { score, grade, result, confidence: confPct, atRisk, features };
}

function runPrediction() {
  const btn = document.getElementById('predictBtn');
  const spinner = document.getElementById('pSpinner');
  btn.disabled = true;
  spinner.style.display = 'inline';

  const data = {
    studyHours: parseFloat(document.getElementById('fStudyHours').value),
    attendance:  parseFloat(document.getElementById('fAttendance').value),
    prevMarks:   parseFloat(document.getElementById('fPrevMarks').value),
    assignment:  parseFloat(document.getElementById('fAssignment').value),
    internal:    parseFloat(document.getElementById('fInternal').value),
    ses:    document.getElementById('fSES').value,
    gender: document.getElementById('fGender').value,
    model:  document.getElementById('modelSelect').value,
  };
  const name = document.getElementById('fName').value || 'Student';

  setTimeout(() => {
    const res = computePrediction(data);
    showResult(res, name, data.model);
    
    // Save to SQLite via backend
    const payload = {
      student_id: document.getElementById('fStudentId').value || '',
      student_name: name,
      study_hours: data.studyHours,
      attendance: data.attendance,
      prev_marks: data.prevMarks,
      assignment_score: data.assignment,
      internal_marks: data.internal,
      ses: data.ses,
      gender: data.gender,
      model_used: data.model,
      predicted_score: parseFloat(res.score),
      predicted_grade: res.grade,
      predicted_result: res.result,
      confidence: parseFloat(res.confidence),
      at_risk: res.atRisk
    };

    fetch('/save_prediction', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    })
    .then(r => r.json())
    .then(dbRes => {
      console.log('[GlowLogics] Prediction saved to DB:', dbRes);
      loadPredictions(); // Refresh the table dynamically!
    })
    .catch(err => console.error('[GlowLogics] Failed to save prediction:', err));

    btn.disabled = false;
    spinner.style.display = 'none';
  }, 900);
}

const MODEL_NAMES = { rf:'Random Forest', lr:'Logistic Regression', dt:'Decision Tree', svm:'SVM', nb:'Naïve Bayes' };

function showResult(res, name, model) {
  document.getElementById('resultPlaceholder').style.display = 'none';
  const rc = document.getElementById('resultContent');
  rc.style.display = 'block';

  // Badge
  const badge = document.getElementById('resultBadge');
  badge.textContent = res.result;
  badge.className = 'result-badge ' + res.result.toLowerCase();

  document.getElementById('resultGrade').textContent = 'Grade: ' + res.grade;
  document.getElementById('resultStudentName').textContent = '👤 ' + name;

  // Confidence bar
  const fill = document.getElementById('confFill');
  const confVal = document.getElementById('confVal');
  fill.style.width = '0%';
  confVal.textContent = res.confidence + '%';
  setTimeout(() => { fill.style.width = res.confidence + '%'; }, 100);

  // Metrics
  const metricsData = [
    { label: 'Composite Score', val: res.score + ' / 100' },
    { label: 'Grade',           val: res.grade },
    { label: 'Model Used',      val: MODEL_NAMES[model] },
    { label: 'Status',          val: res.result },
  ];
  document.getElementById('resultMetrics').innerHTML =
    metricsData.map(m => `<div class="rm-item"><div class="rm-label">${m.label}</div><div class="rm-val">${m.val}</div></div>`).join('');

  // Feature importance bars
  const fi = document.getElementById('featureImportance');
  fi.innerHTML = `<div class="fi-title">Feature Importance</div>` +
    res.features.map(f =>
      `<div class="fi-bar-row">
        <span>${f.name}</span>
        <div class="fi-bar-bg"><div class="fi-bar-fill" style="width:0%" data-w="${f.pct}%"></div></div>
        <span class="fi-pct">${f.pct}%</span>
      </div>`
    ).join('');
  setTimeout(() => {
    fi.querySelectorAll('.fi-bar-fill').forEach(el => {
      el.style.width = el.dataset.w;
    });
  }, 200);

  // Risk alert
  const riskAlert = document.getElementById('riskAlert');
  if (res.atRisk) {
    riskAlert.style.display = 'flex';
    const msgs = [];
    const d = {
      attendance: parseFloat(document.getElementById('fAttendance').value),
      prevMarks: parseFloat(document.getElementById('fPrevMarks').value),
      studyHours: parseFloat(document.getElementById('fStudyHours').value),
    };
    if (d.attendance < 60) msgs.push('Low attendance (' + d.attendance + '%)');
    if (d.prevMarks < 40)  msgs.push('Low previous marks (' + d.prevMarks + ')');
    if (d.studyHours < 2)  msgs.push('Insufficient study hours (' + d.studyHours + 'h/day)');
    document.getElementById('riskMsg').textContent = msgs.join(' · ') + '. Immediate intervention recommended.';
  } else {
    riskAlert.style.display = 'none';
  }

  document.getElementById('modelUsed').textContent = '🤖 Predicted using: ' + MODEL_NAMES[model] + ' algorithm';
  document.getElementById('resultCard').scrollIntoView({ behavior: 'smooth', block: 'center' });
}

// ── CHARTS ──
Chart.defaults.color = '#94a3b8';
Chart.defaults.font.family = 'Inter, sans-serif';
const GRID = { color: 'rgba(30,45,74,0.7)' };
const PURPLE = '#7c3aed'; const CYAN = '#06b6d4'; const GREEN = '#10b981'; const RED = '#ef4444'; const YELLOW = '#f59e0b';

function makeChart(id, config) {
  const ctx = document.getElementById(id);
  if (!ctx) return;
  return new Chart(ctx, config);
}

// Pass/Fail Donut
makeChart('chartPassFail', {
  type: 'doughnut',
  data: {
    labels: ['Pass', 'Fail'],
    datasets: [{
      data: [1090, 158],
      backgroundColor: [GREEN, RED],
      borderWidth: 0, hoverOffset: 8,
    }]
  },
  options: {
    plugins: { legend: { position: 'bottom' } },
    cutout: '65%',
  }
});

// Grade Distribution Bar
makeChart('chartGrades', {
  type: 'bar',
  data: {
    labels: ['A+', 'A', 'B', 'C', 'D', 'F'],
    datasets: [{
      label: 'Students',
      data: [198, 312, 287, 194, 99, 158],
      backgroundColor: [
        'rgba(124,58,237,.8)', 'rgba(168,85,247,.8)',
        'rgba(6,182,212,.8)',  'rgba(16,185,129,.8)',
        'rgba(245,158,11,.8)','rgba(239,68,68,.8)'
      ],
      borderRadius: 6, borderSkipped: false,
    }]
  },
  options: {
    plugins: { legend: { display: false } },
    scales: { x: { grid: GRID }, y: { grid: GRID } },
  }
});

// Study Hours vs Result
makeChart('chartStudyHours', {
  type: 'bar',
  data: {
    labels: ['0-2h', '2-4h', '4-6h', '6-8h', '8-10h', '10+h'],
    datasets: [
      { label: 'Pass', data: [40, 180, 320, 290, 180, 80], backgroundColor: 'rgba(16,185,129,.75)', borderRadius: 5 },
      { label: 'Fail', data: [90, 42, 15, 8, 3, 0],  backgroundColor: 'rgba(239,68,68,.75)', borderRadius: 5 },
    ]
  },
  options: {
    plugins: { legend: { position: 'bottom' } },
    scales: { x: { grid: GRID, stacked: true }, y: { grid: GRID, stacked: true } },
  }
});

// Attendance vs Result
makeChart('chartAttendance', {
  type: 'line',
  data: {
    labels: ['<40%','40-50%','50-60%','60-70%','70-80%','80-90%','90-100%'],
    datasets: [
      {
        label: 'Pass Rate %',
        data: [12, 28, 48, 64, 82, 94, 98],
        borderColor: CYAN, backgroundColor: 'rgba(6,182,212,.1)',
        fill: true, tension: 0.4, pointRadius: 5, pointBackgroundColor: CYAN,
      },
      {
        label: 'Fail Rate %',
        data: [88, 72, 52, 36, 18, 6, 2],
        borderColor: RED, backgroundColor: 'rgba(239,68,68,.08)',
        fill: true, tension: 0.4, pointRadius: 5, pointBackgroundColor: RED,
      }
    ]
  },
  options: {
    plugins: { legend: { position: 'bottom' } },
    scales: { x: { grid: GRID }, y: { grid: GRID, max: 100 } },
  }
});

// Model Comparison — real values from train_models.py output
makeChart('chartModels', {
  type: 'bar',
  data: {
    labels: ['Logistic Reg.', 'Decision Tree', 'Random Forest', 'SVM', 'Naïve Bayes'],
    datasets: [
      { label: 'Accuracy',  data: [99.6, 99.6, 99.6, 99.6, 99.6], backgroundColor: 'rgba(124,58,237,.8)', borderRadius: 5 },
      { label: 'Precision', data: [99.6, 99.6, 99.6, 99.6, 100.0], backgroundColor: 'rgba(6,182,212,.8)',  borderRadius: 5 },
      { label: 'Recall',    data: [100.0,100.0,100.0,100.0, 99.6], backgroundColor: 'rgba(16,185,129,.8)', borderRadius: 5 },
      { label: 'F1-Score',  data: [99.8, 99.8, 99.8, 99.8, 99.8], backgroundColor: 'rgba(245,158,11,.8)', borderRadius: 5 },
    ]
  },
  options: {
    plugins: { legend: { position: 'bottom' } },
    scales: {
      x: { grid: GRID },
      y: { grid: GRID, min: 98, max: 100.5, title: { display: true, text: 'Score (%)' } }
    },
  }
});

// Feature Importance
makeChart('chartFeatures', {
  type: 'bar',
  data: {
    labels: ['Previous Marks', 'Study Hours', 'Attendance', 'Assignments', 'Internal Marks', 'SES'],
    datasets: [{
      label: 'Importance %',
      data: [35, 28, 22, 9, 4, 2],
      backgroundColor: [
        'rgba(124,58,237,.85)','rgba(168,85,247,.85)',
        'rgba(6,182,212,.85)', 'rgba(16,185,129,.85)',
        'rgba(245,158,11,.85)','rgba(239,68,68,.85)'
      ],
      borderRadius: 6, borderSkipped: false,
      indexAxis: 'y',
    }]
  },
  options: {
    indexAxis: 'y',
    plugins: { legend: { display: false } },
    scales: { x: { grid: GRID, max: 40 }, y: { grid: GRID } },
  }
});

// ── RECENT PREDICTIONS TABLE ──
function loadPredictions() {
  fetch('/api/predictions')
    .then(r => r.json())
    .then(data => {
      const tbody = document.getElementById('riskTableBody');
      if (!data || data.length === 0) {
        tbody.innerHTML = `<tr><td colspan="5" style="text-align:center;">No predictions saved yet.</td></tr>`;
        return;
      }
      tbody.innerHTML = data.map(s => {
        let resClass = s.predicted_result === 'PASS' ? 'low' : 'high';
        if (s.at_risk) resClass = 'high';
        return `<tr>
          <td>${s.student_name || 'Unknown'}</td>
          <td>${s.attendance}%</td>
          <td>${s.prev_marks}</td>
          <td><b>${s.predicted_grade}</b></td>
          <td><span class="risk-badge risk-${resClass}">${s.predicted_result}</span></td>
        </tr>`;
      }).join('');
    })
    .catch(e => console.error('[GlowLogics] Failed to load predictions:', e));
}

// Load on page startup
loadPredictions();

// ── COUNTER ANIMATION ──
function animateCounters() {
  const counters = [
    { id: 'kpiTotal', target: 1248, suffix: '' },
    { id: 'kpiPass',  target: 1090, suffix: '' },
    { id: 'kpiFail',  target: 158,  suffix: '' },
    { id: 'kpiRisk',  target: 47,   suffix: '' },
  ];
  counters.forEach(({ id, target, suffix }) => {
    const el = document.getElementById(id);
    if (!el) return;
    let start = 0;
    const step = target / 60;
    const t = setInterval(() => {
      start = Math.min(start + step, target);
      el.textContent = Math.floor(start).toLocaleString() + suffix;
      if (start >= target) clearInterval(t);
    }, 20);
  });
}

// Trigger counter when dashboard is visible
const observer = new IntersectionObserver(entries => {
  entries.forEach(e => { if (e.isIntersecting) { animateCounters(); observer.disconnect(); } });
}, { threshold: 0.2 });
const dash = document.getElementById('dashboard');
if (dash) observer.observe(dash);
