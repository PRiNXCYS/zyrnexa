// Scoring for the "Would you keep it?" page. Pure functions, usable in the browser and in node.
// A sample counts as correct only if the player's answer equals its verdict.
// Missing answers are wrong. Keeping every sample can never score 100%.
function score(answers, samples) {
  const byFilter = {};
  let correct = 0;
  for (const s of samples) {
    const ok = answers[s.id] === s.verdict;
    if (ok) correct++;
    if (s.verdict === "drop") {
      const f = s.filter || "other";
      byFilter[f] = byFilter[f] || { caught: 0, total: 0 };
      byFilter[f].total++;
      if (ok) byFilter[f].caught++;
    }
  }
  return { correct, total: samples.length, byFilter };
}

// ZYRNEXA's filters made the verdicts, so they are right on every sample.
function zyrnexaScore(samples) {
  const answers = {};
  for (const s of samples) answers[s.id] = s.verdict;
  const r = score(answers, samples);
  return { correct: r.correct, total: r.total };
}

if (typeof module !== "undefined") module.exports = { score, zyrnexaScore };
