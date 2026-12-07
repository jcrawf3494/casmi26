'use strict';

const repository = 'https://github.com/jcrawf3494/casmi26';
const archive = `${repository}/blob/main`;

// m/z, relative intensity as recorded by MassBank (base peak = 999).
const spectra = {
  30: {
    record: 'EA030303',
    observation: 'The intact ion is the tallest peak. The 138.07 fragment is only 4% as strong.',
    peaks: [[138.0662, 41], [195.0879, 999]],
  },
  45: {
    record: 'EA030304',
    observation: 'The 138.07 fragment grows to half the height of the intact-ion peak, and three smaller fragment peaks appear.',
    peaks: [[69.0448, 3], [83.0601, 3], [110.0714, 18], [138.0662, 503], [195.0878, 999]],
  },
  60: {
    record: 'EA030305',
    observation: 'The 138.07 fragment is the tallest peak. The intact ion is 44% as strong.',
    peaks: [
      [56.0494, 5], [69.0447, 27], [82.0525, 2], [83.0603, 32], [109.0396, 10],
      [110.0712, 110], [111.0554, 6], [123.0426, 11], [138.0662, 999], [195.0877, 443],
    ],
  },
};

const percentage = value => `${value}%`;
const mzPosition = mz => (mz - 50) / 1.5;
const energyButtons = Array.from(document.querySelectorAll('[data-energy]'));
const plot = document.querySelector('#peak-plot');
const peakReadout = document.querySelector('#peak-readout');
const energyResult = document.querySelector('#energy-result');
const comparisonFragmentMz = 138.0662;
const peakMatchTolerance = 0.02;
let selectedMz = comparisonFragmentMz;

function renderSpectrum(energy) {
  const { record, observation, peaks } = spectra[energy];
  energyButtons.forEach(button => button.setAttribute('aria-pressed', button.dataset.energy === energy));
  document.querySelector('#spectrum-source').href =
    `https://raw.githubusercontent.com/MassBank/MassBank-data/2026.11/Eawag/MSBNK-Eawag-${record}.txt`;
  const setting = document.createElement('strong');
  setting.textContent = `At ${energy}%`;
  energyResult.replaceChildren(setting, ` ${observation}`);
  plot.querySelectorAll('.peak').forEach(button => button.remove());
  const positions = peaks.map(([mz]) => mzPosition(mz));

  function selectPeak(index) {
    const [mz, relativeIntensity] = peaks[index];
    selectedMz = mz;
    plot.querySelectorAll('.peak').forEach((button, peakIndex) => {
      button.setAttribute('aria-pressed', peakIndex === index);
    });
    peakReadout.querySelector('.control-label').textContent = mz > 195 ? 'Intact ion (precursor)' : 'Fragment ion';
    peakReadout.querySelector('strong').firstChild.textContent = `${mz.toFixed(4)} `;
    peakReadout.lastElementChild.textContent = `${(relativeIntensity / 999 * 100).toFixed(1).replace(/\.0$/, '')}% relative intensity`;
  }

  peaks.forEach(([mz, relativeIntensity], index) => {
    const position = positions[index];
    const previous = positions[index - 1] ?? 0;
    const next = positions[index + 1] ?? 100;
    const left = Math.min((position - previous) / 2, 2.3);
    const right = Math.min((next - position) / 2, 2.3);
    const button = document.createElement('button');
    button.type = 'button';
    button.className = position > 90 ? 'peak edge' : 'peak';
    button.style.setProperty('--start', percentage(position - left));
    button.style.setProperty('--width', percentage(left + right));
    button.style.setProperty('--center', percentage(left / (left + right) * 100));
    button.style.setProperty('--y', percentage(relativeIntensity / 999 * 100));
    button.setAttribute('aria-label', `m/z ${mz.toFixed(4)}, ${(relativeIntensity / 999 * 100).toFixed(1)}% relative intensity`);
    button.setAttribute('aria-pressed', 'false');

    const stick = document.createElement('i');
    stick.setAttribute('aria-hidden', 'true');
    stick.style.animationDelay = `${index * 22}ms`;
    const annotation = document.createElement('span');
    annotation.className = 'peak-annotation';
    annotation.setAttribute('aria-hidden', 'true');
    annotation.textContent = mz.toFixed(2);
    button.append(stick, annotation);
    button.addEventListener('click', () => selectPeak(index));
    plot.append(button);
  });
  const match = peaks.findIndex(([mz]) => Math.abs(mz - selectedMz) < peakMatchTolerance);
  selectPeak(match >= 0 ? match : peaks.findIndex(([mz]) => mz === comparisonFragmentMz));
}

energyButtons.forEach(button => button.addEventListener('click', () => renderSpectrum(button.dataset.energy)));
renderSpectrum('60');

const rankSlider = document.querySelector('#rank');
function updateRank() {
  const rank = Number(rankSlider.value);
  const missed = rank > 25;
  const reciprocalRank = missed ? 0 : 1 / rank;
  const mean = (reciprocalRank + 1 / 2 + 1 / 5) / 3;
  const label = missed ? 'Miss' : `Rank ${rank}`;
  document.querySelector('#rank-label').textContent = label;
  rankSlider.setAttribute('aria-valuetext', label);
  document.querySelector('#reciprocal-rank').textContent = reciprocalRank.toFixed(3);
  document.querySelector('#example-mrr').textContent = mean.toFixed(3);
}
rankSlider.addEventListener('input', updateRank);
updateRank();

const stepButtons = Array.from(document.querySelectorAll('[data-step]'));
function showStep(step) {
  stepButtons.forEach(button => {
    const selected = button.dataset.step === step;
    button.setAttribute('aria-pressed', selected);
    const panel = document.getElementById(button.getAttribute('aria-controls'));
    panel.hidden = !selected;
    panel.classList.toggle('active', selected);
  });
}
stepButtons.forEach(button => button.addEventListener('click', () => showStep(button.dataset.step)));
showStep('plan');

const scoreDescriptions = {
  library: ['Library baseline.', 'Entropy similarity with a 20 ppm precursor window scored 0.149. Widening the window to 30 ppm left the reported score unchanged.'],
  fusion: ['Library + retrieval.', 'The project combined ranked structure candidates from a learned ranker and COCONUT with library matches. A source-based prior was part of the reported 0.244 run.'],
  reproduction: ['Reproduced pipeline.', 'The four-model challenger run tied the reproduced public baseline at 0.481. The saved notebook captured the setup and smoke test.'],
  apex: ['Apex-based run.', 'The project scored 0.509 with a family-based overlay and candidate comparisons on the reported 0.502 Apex reference. Related runs also scored 0.509 at leaderboard precision.'],
};
const scoreButtons = Array.from(document.querySelectorAll('[data-score]'));
const boardDetail = document.querySelector('#board-detail');
scoreButtons.forEach(button => {
  button.addEventListener('click', () => {
    scoreButtons.forEach(option => option.setAttribute('aria-pressed', option === button));
    const [title, description] = scoreDescriptions[button.dataset.score];
    const label = document.createElement('strong');
    label.textContent = title;
    boardDetail.replaceChildren(label, ` ${description}`);
  });
});

// Measured session totals from result write-ups, ledgers, and executed notebook metadata.
const runtimes = [
  ['001', 'Initial exploration', 1.9],
  ['002', 'Library baseline v3', 13.3],
  ['002', 'Entropy baseline v4', 20.8],
  ['002', 'Uncapped v5', 20.5],
  ['002', '30 ppm v6, Better', 26],
  ['002', '30 ppm v6, Best', 29.2],
  ['003', 'Similarity ceiling', 3],
  ['004', 'Evaluation harness v2', 19],
  ['004', 'Evaluation harness v2 cache rerun', 3.6, 'executed_experiments/exp_004/exp_004_cv-harness_v2__20261011-1903.ipynb'],
  ['004', 'Evaluation harness v3', 21.3],
  ['005', 'Candidate database build v2', 232.1],
  ['006', 'Kaggle offline dry run', 5],
  ['008', 'Evaluation checks', 3.7],
  ['009', 'Test–train twin check', 6.1],
  ['010', 'Library tuning sweep', 49.3],
  ['012', 'Instrument pair census', 1.6],
  ['014', 'Analog propagation', 49.6],
  ['015', 'Spectrum fingerprint ranker', 41.6],
  ['016', 'Candidate pool density ladder', 45],
  ['017', 'Calibrated fingerprint v1', 27.2, 'docs/REVIEW_EXP017_019_2026-10-14.md'],
  ['017', 'Calibrated fingerprint v2', 15.1],
  ['018', 'Formula hypotheses v1', 9.2, 'docs/REVIEW_EXP017_019_2026-10-14.md'],
  ['018', 'Formula hypotheses v3', 13.2],
  ['019', 'Error-aware decoder v1', 21.3, 'docs/REVIEW_EXP017_019_2026-10-14.md'],
  ['020', 'Analog graph edits v1', 26.3],
  ['020', 'Analog graph edits v1 cached resume', 12.3],
  ['020', 'Analog graph edits v2', 202.6],
  ['021', 'Pool-excluded bit labels v2', 12.2],
  ['024', 'Candidate window recall, including restart', 30.7],
  ['025', 'Candidate slate shrinking', 6.1],
  ['026', 'Masked-peak pretraining, final resumed session', 22.1],
  ['027', 'Production ranker, path A', 52.3],
  ['027', 'Production ranker, path B', 59.8],
  ['028', 'Fused submission, path A', 18.8],
  ['028', 'Fused submission, path B', 18.6],
  ['028', 'Ranker-first submission', 20.1],
  ['028', 'Analog-tail submission', 35.8, 'scored_notebooks.md#L63'],
  ['028', 'Source-prior submission v4', 17.9, 'next72_20261025/results.md'],
  ['029', 'Held-out candidate pool evaluation v2', 99.3],
  ['030', 'Fusion gate sweep', 28.4],
  ['031', 'Ranker source-bias check v3', 15.9, 'executed_experiments/exp_031/exp_031_ranker-source-bias_v3__20261021-0219.ipynb'],
  ['032', 'Analog propagation v2', 30.9, 'executed_experiments/exp_032/exp_032_analog-union-pool_v2__20261020-1424.ipynb'],
  ['033', 'PubChem natural-products slice', 21],
  ['034', 'Channel disagreement', 1.6],
  ['034', 'Channel disagreement v2', 1.3],
  ['035', 'Candidate window sweep', 14.7],
  ['036', 'Source-prior sweep', 15.4],
  ['037', 'Rank histogram', 2],
  ['038', 'Pool-failure router', 2.4],
  ['041', 'Query profile', 1.6],
  ['041', 'Query profile v2', 1.8],
  ['042', 'Coverage census', 25.8],
  ['043', 'Ranking feasibility v2', 12.9],
  ['046', 'Wildcard finishing run', 63, 'wildcard_finish_20261026/results.md'],
  ['046', 'Wildcard recovery run', 51.9, 'wildcard_recovery_20261026/results.md'],
  ['047', 'Formula window v3', 4],
  ['047', 'Formula window v2', 2.6],
  ['048', 'Pool dilution v1', 2.7],
  ['048', 'Pool dilution v2', 2.6],
  ['049', 'Hard-negative ranking', 41.857, 'large_gain_20261026/results.md'],
  ['049', 'Revised hard-negative ranking', 56.3, 'hard_negative_v2_20261027/results.md'],
  ['050', 'Forward fragment evidence', 195.248, 'large_gain_20261026/results_exp_050.md'],
  ['050', 'Forward evidence replay', 210.1, 'forward_finish_20261027/results.md'],
  ['052', 'Comparison asset export', 55],
  ['054', 'Natural-product ranking audit', 2.6],
  ['055', 'MassSpecGym ingestion', 15.8],
  ['057', 'Rank fusion and isomer replay', 16.8],
  ['059', 'Evidence ranker v1', 35.4],
  ['060', 'Evidence ranker v2', 24.3],
  ['061', 'Evidence-ranker dry run v1', 40, 'PROJECT_STATE.md'],
  ['061', 'Evidence-ranker submission v2', 1335.868582 / 60, 'executed_experiments/exp_061/exp_061_evidence-ranker-submission_v2__20261104-1700.ipynb'],
  ['069', 'GLACIER synthetic spectrum corpus', 83.08],
  ['070', 'Synthetic and measured ablation, Good tier', 11.4],
  ['070', 'Synthetic and measured ablation, Better tier', 10.67],
  ['071', 'Scratch Qwen v1', 11.65],
  ['071', 'Scratch Qwen v2', 10.2],
  ['081', 'Baseline execution audit v2', 110 + 44 / 60],
  ['088', 'Baseline replay v4', 27018.662873 / 60],
  ['091', 'Attention and multispectrum controls', 100],
  ['092', 'Candidate-aware cross-encoder', 25.8],
  ['103', 'FRIGID benchmark, final resumed session', 348],
  ['105', 'Qwen generator training and evaluation', 150.8],
  ['106', 'Decoder data-path audit', 8.2],
  ['108', 'Candidate identity audit', 23.6],
  ['109', 'Precursor mass offset audit', 2.1],
  ['110', 'Isotope satellite audit', 2.6],
  ['112', 'Edit pilot packaging', 33.4, 'PROJECT_STATE.md'],
  ['113', 'Edit pilot v2, full visible run', 169.1, 'PROJECT_STATE.md'],
  ['114', 'Pre-fusion replay, saved Kaggle run', 8942.609645 / 60],
  ['117', 'Qwen generator packaging', 18.2],
  ['118', 'Qwen overlay, saved Kaggle run', 247, 'PROJECT_STATE.md'],
  ['119', 'Confidence gate check', 8.5],
  ['120', 'Class 3 miss analysis', 10.7],
  ['121', 'Transformation library build', 423.4],
  ['122', 'Formula hypothesis calibration', 28.2],
  ['126', 'Candidate union reranking', 0.6],
  ['129', 'Mined edits v2, full visible run', 10777.345348 / 60, 'executed_experiments/exp_129/exp_129_mined-edits-submission_v2__20261121-0430.ipynb'],
  ['130', 'FRIGID gated generation sweep', 183.7],
  ['136', 'Class 3 decision checks', 5],
  ['137', 'Router evaluation, full visible run', 10874.429264 / 60, 'executed_experiments/exp_137/exp_137_router-board-read__20261124-0236.ipynb'],
  ['139', 'Metric identity audit', 47.8],
  ['141', 'FRIGID decoding benchmark', 453],
  ['142', 'Delta-fingerprint training', 11.1],
  ['143', 'Top-two comparison model', 19.7],
  ['144', 'Top-two comparison, full visible run', 9686.683015 / 60, 'executed_experiments/exp_144/exp_144_duel-board-read__20261123-0604.ipynb'],
  ['145', 'Taxonomy prior v1', 6.2, 'executed_experiments/exp_145/results.md'],
  ['145', 'Taxonomy prior v2', 34.5, 'executed_experiments/exp_145/exp145_results.md'],
  ['146', 'Class 3 ranker', 7.4, 'executed_experiments/exp_146/exp146_results.md'],
  ['147', 'Taxonomy prior, full visible run', 158.2, 'executed_experiments/exp_147/exp147_results.md'],
  ['148', 'Test-set families diagnostic', 1.3, 'executed_experiments/exp_148/exp148_results.md'],
  ['149', 'Glycoside coverage diagnostic', 0.9, 'executed_experiments/exp_149/exp149_results.md'],
];

function repositoryLink(path, title) {
  const link = document.createElement('a');
  link.href = `${archive}/${path}`;
  link.textContent = title;
  return link;
}

const runtimeRows = document.querySelector('#runtime-rows');
runtimes.forEach(([id, description, duration, source]) => {
  const row = runtimeRows.insertRow();
  row.insertCell().textContent = `Exp ${id}`;
  row.insertCell().append(repositoryLink(source ?? `executed_experiments/exp_${id}/results.md`, description));
  row.insertCell().textContent = duration.toFixed(1);
});
const hours = runtimes.reduce((total, [, , minutes]) => total + minutes, 0) / 60;
document.querySelector('#hours-stat').textContent = `≈${hours.toFixed(1)} h`;
document.querySelector('#hours-label').textContent = `documented notebook time across ${runtimes.length} sessions`;

const repositoryLinks = document.querySelector('#repository-links');
repositoryLinks.append('Project records. ',
  repositoryLink('experiments/experiments.csv', 'Experiment register'), ' · ',
  repositoryLink('scored_notebooks.md', 'Score ledger'), ' · ',
  repositoryLink('rules.md', 'Project rules'), ' · ',
  repositoryLink('docs/SETUP.md', 'Setup guide'));
