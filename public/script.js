document.getElementById('predict-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  const form = e.target;
  const data = Object.fromEntries(new FormData(form).entries());

  // Convert numeric fields
  ['funding','founders','experience','team_size','burn_rate','active_customers','retention'].forEach(k => {
    if (data[k] !== undefined) data[k] = Number(data[k]);
  });

  const payload = {
    funding: data.funding,
    founders: data.founders,
    experience: data.experience,
    industry: data.industry,
    team_size: data.team_size,
    competition: data.competition,
    burn_rate: data.burn_rate,
    active_customers: data.active_customers,
    retention: data.retention
  };

  const res = await fetch('/api/predict', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload)
  });

  const json = await res.json();
  const out = document.getElementById('result');
  if (res.ok) {
    out.innerText = `Prediction: ${json.prediction} — Probability: ${json.probability}`;
  } else {
    out.innerText = `Error: ${json.error || JSON.stringify(json)}`;
  }
});
