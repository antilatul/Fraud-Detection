const MODEL_RESULTS = {
  "Logistic Regression": { roc_auc:0.9973, f1:0.6047, precision:0.4382, recall:0.975  },
  "Random Forest":       { roc_auc:0.9983, f1:0.8205, precision:0.8421, recall:0.800  },
  "Gradient Boosting":   { roc_auc:0.9982, f1:0.8718, precision:0.8947, recall:0.850  }
};

const FEATURE_IMPORTANCE = {
  card_age_log:0.389, risk_score:0.216, gap_log:0.146, dist_log:0.098,
  amount_log:0.034, amt_vs_avg_ratio:0.025, merchant_risk:0.024,
  is_foreign:0.022, is_far_txn:0.015, hour_cos:0.008
};

const SAMPLE_TXNS = [
  {id:'TXN009811',ts:'14:58',amt:42.30,  merchant:'grocery',foreign:0,prob:0.001,fraud:0},
  {id:'TXN009812',ts:'15:00',amt:189.90, merchant:'retail', foreign:0,prob:0.032,fraud:0},
  {id:'TXN_F001', ts:'02:14',amt:3250.00,merchant:'online', foreign:1,prob:0.982,fraud:1},
  {id:'TXN009813',ts:'15:02',amt:22.00,  merchant:'dining', foreign:0,prob:0.008,fraud:0},
  {id:'TXN_F002', ts:'03:47',amt:899.50, merchant:'atm',    foreign:1,prob:0.941,fraud:1},
  {id:'TXN009814',ts:'15:04',amt:55.80,  merchant:'gas',    foreign:0,prob:0.019,fraud:0},
  {id:'TXN_F003', ts:'01:23',amt:4100.00,merchant:'travel', foreign:1,prob:0.976,fraud:1},
  {id:'TXN009815',ts:'15:06',amt:130.00, merchant:'online', foreign:0,prob:0.045,fraud:0},
  {id:'TXN009816',ts:'15:08',amt:18.40,  merchant:'grocery',foreign:0,prob:0.003,fraud:0},
  {id:'TXN_F004', ts:'04:55',amt:2780.00,merchant:'online', foreign:1,prob:0.995,fraud:1},
  {id:'TXN009817',ts:'15:10',amt:67.20,  merchant:'dining', foreign:0,prob:0.011,fraud:0},
  {id:'TXN009818',ts:'15:12',amt:200.00, merchant:'travel', foreign:0,prob:0.055,fraud:0},
  {id:'TXN_F005', ts:'00:31',amt:560.00, merchant:'atm',    foreign:1,prob:0.872,fraud:1},
  {id:'TXN009819',ts:'15:14',amt:34.00,  merchant:'gas',    foreign:0,prob:0.007,fraud:0},
  {id:'TXN009820',ts:'15:16',amt:89.99,  merchant:'retail', foreign:0,prob:0.021,fraud:0},
  {id:'TXN_F006', ts:'02:59',amt:1850.00,merchant:'online', foreign:1,prob:0.963,fraud:1},
  {id:'TXN009821',ts:'15:18',amt:45.00,  merchant:'grocery',foreign:0,prob:0.002,fraud:0},
  {id:'TXN009822',ts:'15:20',amt:310.00, merchant:'travel', foreign:0,prob:0.048,fraud:0},
  {id:'TXN_F007', ts:'03:12',amt:6700.00,merchant:'atm',    foreign:1,prob:0.991,fraud:1},
  {id:'TXN009823',ts:'15:22',amt:12.50,  merchant:'dining', foreign:0,prob:0.006,fraud:0},
];

// Clock
setInterval(() => {
  const el = document.getElementById('headerTime');
  if(el) el.textContent = new Date().toLocaleTimeString('en-US',{hour12:false});
}, 1000);

// Chart defaults
Chart.defaults.color = '#5a6a7a';
Chart.defaults.borderColor = '#1e2a38';
Chart.defaults.font.family = "'IBM Plex Mono', monospace";
Chart.defaults.font.size = 11;

function buildAucChart() {
  const ctx = document.getElementById('aucChart');
  if(!ctx) return;
  const labels = Object.keys(MODEL_RESULTS);
  new Chart(ctx, {
    type: 'bar',
    data: {
      labels,
      datasets: [
        {label:'ROC-AUC',  data:labels.map(k=>MODEL_RESULTS[k].roc_auc),  backgroundColor:'rgba(0,184,217,.7)',  borderRadius:3},
        {label:'F1 Score', data:labels.map(k=>MODEL_RESULTS[k].f1),       backgroundColor:'rgba(0,214,143,.7)',  borderRadius:3},
        {label:'Precision',data:labels.map(k=>MODEL_RESULTS[k].precision), backgroundColor:'rgba(255,165,2,.7)',  borderRadius:3},
        {label:'Recall',   data:labels.map(k=>MODEL_RESULTS[k].recall),   backgroundColor:'rgba(255,71,87,.7)',  borderRadius:3},
      ]
    },
    options: {
      responsive:true, maintainAspectRatio:false,
      plugins:{legend:{position:'top'}},
      scales:{
        y:{min:0.4,max:1.02,grid:{color:'#1e2a38'},ticks:{callback:v=>v.toFixed(2)}},
        x:{grid:{display:false}}
      }
    }
  });
}

function buildFIChart() {
  const ctx = document.getElementById('fiChart');
  if(!ctx) return;
  const entries = Object.entries(FEATURE_IMPORTANCE);
  const labels  = entries.map(([k])=>k.replace(/_/g,' '));
  const values  = entries.map(([,v])=>+(v*100).toFixed(2));
  const colors  = values.map(v=> v>20?'rgba(255,71,87,.75)': v>10?'rgba(255,165,2,.75)':'rgba(0,184,217,.65)');
  new Chart(ctx, {
    type:'bar',
    data:{labels, datasets:[{label:'Importance (%)',data:values,backgroundColor:colors,borderRadius:3}]},
    options:{
      indexAxis:'y', responsive:true, maintainAspectRatio:false,
      plugins:{legend:{display:false}},
      scales:{x:{grid:{color:'#1e2a38'},ticks:{callback:v=>v+'%'}},y:{grid:{display:false}}}
    }
  });
}

function buildTable() {
  const MC = {online:'m-online',atm:'m-atm',travel:'m-travel',retail:'m-retail',grocery:'m-grocery',dining:'m-dining',gas:'m-gas'};
  const tbody = document.getElementById('txnTableBody');
  if(!tbody) return;
  tbody.innerHTML = SAMPLE_TXNS.map(t => {
    const pct = (t.prob*100).toFixed(1);
    const clr = t.fraud?'#ff4757': t.prob>0.4?'#ffa502':'#00d68f';
    const risk = t.prob>0.75?'HIGH': t.prob>0.4?'MEDIUM':'LOW';
    return `<tr class="${t.fraud?'fraud-row':''}">
      <td style="color:#c9d4e0">${t.id}</td>
      <td>${t.ts}</td>
      <td style="color:#fff">$${t.amt.toLocaleString('en-US',{minimumFractionDigits:2})}</td>
      <td><span class="merchant-tag ${MC[t.merchant]||'m-retail'}">${t.merchant}</span></td>
      <td style="color:${t.foreign?'#ffa502':'#5a6a7a'}">${t.foreign?'YES':'no'}</td>
      <td><span class="risk-chip risk-${risk}">${risk}</span></td>
      <td>
        <div class="prob-bar">
          <span style="color:${clr};min-width:36px">${pct}%</span>
          <div class="prob-fill"><div class="prob-fill-inner" style="width:${pct}%;background:${clr}"></div></div>
        </div>
      </td>
      <td><span class="status-chip ${t.fraud?'fraud':'legit'}">${t.fraud?'FRAUD':'LEGIT'}</span></td>
    </tr>`;
  }).join('');
}

async function runPredict() {
  const btn = document.querySelector('.predict-btn');
  btn.textContent = '⟳ Running...';
  btn.disabled = true;
  const body = {
    transaction_id: 'TXN_LIVE_'+Date.now(),
    amount:        parseFloat(document.getElementById('p-amount').value)||100,
    hour:          parseInt(document.getElementById('p-hour').value)||12,
    day_of_week:   new Date().getDay(),
    merchant_cat:  document.getElementById('p-merchant').value,
    distance_km:   parseFloat(document.getElementById('p-distance').value)||10,
    prev_txn_gap:  parseFloat(document.getElementById('p-gap').value)||60,
    user_avg_amt:  parseFloat(document.getElementById('p-avgamt').value)||80,
    card_age_days: parseInt(document.getElementById('p-cardage').value)||365,
    is_foreign:    parseInt(document.getElementById('p-foreign').value)||0,
  };
  try {
    const res  = await fetch('/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
    const data = await res.json();
    showResult(data);
  } catch(err) {
    // Demo mode fallback
    let score = 0;
    if(body.hour<6||body.hour>=22) score+=0.18;
    if(body.is_foreign)            score+=0.25;
    if(body.amount>body.user_avg_amt*3) score+=0.20;
    if(body.prev_txn_gap<5)        score+=0.20;
    if(body.distance_km>100)       score+=0.12;
    if(body.card_age_days<30)      score+=0.10;
    const prob = Math.min(0.99, score + Math.random()*0.05);
    showResult({
      fraud_probability:prob,
      prediction: prob>0.5?'FRAUD':'LEGITIMATE',
      risk_level: prob>0.75?'HIGH': prob>0.4?'MEDIUM':'LOW',
      flags:{is_night:body.hour<6||body.hour>=22,is_foreign:!!body.is_foreign,
             rapid_txn:body.prev_txn_gap<5,large_amount:body.amount>body.user_avg_amt*3,
             far_location:body.distance_km>100,new_card:body.card_age_days<30}
    });
  } finally {
    btn.textContent = '▶ Run Prediction';
    btn.disabled = false;
  }
}

function showResult(data) {
  const isFraud = data.prediction === 'FRAUD';
  const pct     = (data.fraud_probability*100).toFixed(1)+'%';
  const badge   = document.getElementById('resultBadge');
  const prob    = document.getElementById('resultProb');
  const flags   = document.getElementById('resultFlags');
  badge.textContent = data.prediction;
  badge.className   = 'result-badge '+(isFraud?'fraud':'legit');
  prob.textContent  = pct;
  prob.style.color  = isFraud?'#ff4757':'#00d68f';
  const FL = {is_night:'🌙 Night',is_foreign:'🌍 Foreign',rapid_txn:'⚡ Rapid',large_amount:'💰 Large',far_location:'📍 Far',new_card:'💳 New Card'};
  flags.innerHTML = Object.entries(data.flags||{}).map(([k,v])=>
    `<span class="flag-chip ${v?'active':'inactive'}">${FL[k]||k}</span>`).join('');
  document.getElementById('predictResult').classList.remove('hidden');
}

document.addEventListener('DOMContentLoaded', () => {
  buildAucChart();
  buildFIChart();
  buildTable();
});