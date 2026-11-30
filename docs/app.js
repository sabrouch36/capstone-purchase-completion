'use strict';

const FALLBACK = {
  baseline: {tn:2084, fp:0, fn:382, tp:0, accuracy:0.8450932684509327, precision:0, recall:0, f1:0, roc_auc:0.5, average_precision:0.1549067315490673},
  balanced: {tn:1346, fp:738, fn:118, tp:264, accuracy:0.6528791565287916, precision:0.2634730538922156, recall:0.6910994764397905, f1:0.3815028901734104, roc_auc:0.7356284732341147, average_precision:0.3236208747395088}
};
let study = FALLBACK;
let currentModel = 'balanced';
const fmt = n => Number(n).toLocaleString('en-US');
const percent = n => (Number(n) * 100).toFixed(2) + '%';
const cellNames = {tn:'true negatives', fp:'false positives', fn:'false negatives', tp:'true positives'};

function setModel(name) {
  currentModel = name;
  const m = study[name];
  document.querySelectorAll('[data-model]').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.model === name)));
  document.querySelectorAll('[data-value="tp"]').forEach(el => el.textContent = fmt(m.tp));
  document.getElementById('ring-number').textContent = fmt(m.tp);
  document.getElementById('detection-arc').setAttribute('stroke-dasharray', `${100*m.recall} 100`);
  document.getElementById('detection-arc').setAttribute('stroke-opacity', m.recall === 0 ? '0' : '1');
  document.getElementById('detection-description').textContent = `${percent(m.recall)} recall, with ${fmt(m.fp)} false positives.`;
  document.getElementById('matrix-model').textContent = name === 'balanced' ? 'Balanced Logistic Regression · threshold 0.5' : 'Majority reference · always predicts no purchase';
  document.querySelectorAll('[data-cell]').forEach(b => {
    const key = b.dataset.cell;
    b.querySelector('strong').textContent = fmt(m[key]);
    b.setAttribute('aria-label', `${fmt(m[key])} ${cellNames[key]}`);
    b.setAttribute('aria-pressed', 'false');
  });
  document.getElementById('cell-explanation').textContent = name === 'balanced'
    ? `The selected model found ${fmt(m.tp)} purchases and missed ${fmt(m.fn)}. It also generated ${fmt(m.fp)} false positives.`
    : 'The reference labels every session as no purchase. It correctly classifies 2,084 nonpurchases but misses all 382 purchases.';
}

document.querySelectorAll('[data-model]').forEach(button => button.addEventListener('click', () => setModel(button.dataset.model)));
document.querySelectorAll('[data-cell]').forEach(button => button.addEventListener('click', () => {
  document.querySelectorAll('[data-cell]').forEach(b => b.setAttribute('aria-pressed', String(b === button)));
  const m = study[currentModel];
  const n = fmt(m[button.dataset.cell]);
  const messages = {
    tn: `${n} sessions without a purchase were correctly classified as no purchase.`,
    fp: `${n} sessions without a purchase were incorrectly classified as purchases. These are false positives.`,
    fn: `${n} actual purchases were missed because the prediction was no purchase. These are false negatives.`,
    tp: `${n} actual purchases were correctly detected. Recall uses all 382 actual purchases as its denominator.`
  };
  document.getElementById('cell-explanation').textContent = messages[button.dataset.cell];
}));

const findings = {
  pages: {title:'Median product pages visited', subtitle:'Training subset · 7,398 sessions', max:35, rows:[['No purchase',16],['Purchase',29]], format:n=>fmt(n), note:'Purchase sessions visited a median of 29 product pages, compared with 16 for nonpurchase sessions.'},
  duration: {title:'Median product-page duration', subtitle:'Training subset · source-recorded duration units', max:1300, rows:[['No purchase',522.27],['Purchase',1123.47]], format:n=>n.toLocaleString('en-US',{minimumFractionDigits:2,maximumFractionDigits:2}), note:'Duration is reported as recorded by the source. The dataset documentation does not establish a time unit for this report.'},
  visitor: {title:'Purchase rate within visitor category', subtitle:'Training subset · purchases divided by sessions in each category', max:30, rows:[['New visitors · n = 1,020',23.73],['Returning visitors · n = 6,323',14.12],['Other · n = 55',16.36]], format:n=>n.toFixed(2)+'%', note:'New visitors had the highest observed rate. Returning visitors accounted for the most purchases (893). The Other category contains only 55 sessions.'}
};
function setFinding(name) {
  const f = findings[name];
  document.querySelectorAll('[data-finding]').forEach(b=>b.setAttribute('aria-pressed', String(b.dataset.finding===name)));
  document.getElementById('finding-title').textContent = f.title;
  document.getElementById('finding-subtitle').textContent = f.subtitle;
  document.getElementById('finding-note').textContent = f.note;
  const bars = document.getElementById('finding-bars');
  bars.replaceChildren();
  f.rows.forEach(([label,value])=> {
    const row = document.createElement('div'); row.className='finding-bar-row';
    const head = document.createElement('div'); head.className='finding-bar-head';
    const text = document.createElement('span'); text.textContent=label;
    const number = document.createElement('strong'); number.textContent=f.format(value);
    head.append(text,number);
    const track=document.createElement('div'); track.className='finding-bar-track'; track.setAttribute('aria-hidden','true');
    const fill=document.createElement('div'); fill.className='finding-bar-fill'; fill.style.width=`${value/f.max*100}%`; track.append(fill);
    row.append(head,track); bars.append(row);
  });
}
document.querySelectorAll('[data-finding]').forEach(b=>b.addEventListener('click',()=>setFinding(b.dataset.finding)));

function renderComparison() {
  const container=document.getElementById('metric-comparison'); container.replaceChildren();
  [['accuracy','Accuracy'],['precision','Purchase precision'],['recall','Purchase recall'],['f1','Purchase F1']].forEach(([key,label])=>{
    const group=document.createElement('div'); group.className='comparison-row';
    const title=document.createElement('h4'); title.textContent=label; group.append(title);
    ['baseline','balanced'].forEach(name=>{
      const value=study[name][key];
      const row=document.createElement('div'); row.className='comparison-bar-row'+(name==='balanced'?' selected':'');
      row.setAttribute('aria-label',`${name==='balanced'?'Balanced model':'Majority reference'} ${label}: ${value.toFixed(4)}`);
      const track=document.createElement('div'); track.className='comparison-bar'; track.setAttribute('aria-hidden','true');
      const fill=document.createElement('span'); fill.style.width=`${value*100}%`; track.append(fill);
      const score=document.createElement('span'); score.className='comparison-number'; score.textContent=value.toFixed(3);
      row.append(track,score); group.append(row);
    });
    container.append(group);
  });
}

const dialog=document.getElementById('figure-dialog');
document.querySelectorAll('[data-figure]').forEach(button=>button.addEventListener('click',()=>{
  const img=document.getElementById('figure-image');
  img.src='assets/'+button.dataset.figure; img.alt=button.dataset.caption;
  document.getElementById('figure-caption').textContent=button.dataset.caption;
  dialog.showModal();
}));
dialog.querySelector('.dialog-close').addEventListener('click',()=>dialog.close());
dialog.addEventListener('click',e=>{if(e.target===dialog){const b=dialog.getBoundingClientRect();if(e.clientX<b.left||e.clientX>b.right||e.clientY<b.top||e.clientY>b.bottom)dialog.close();}});

setFinding('pages'); renderComparison(); setModel('balanced');
fetch('data/study.json').then(r=>{if(!r.ok)throw new Error('Study data unavailable');return r.json();}).then(data=>{
  if(!data.baseline||!data.balanced||data.balanced.tp+data.balanced.fn!==382)throw new Error('Unexpected study data');
  study=data;setModel(currentModel);renderComparison();
}).catch(()=>{/* Embedded values preserve the verified report results if data loading is unavailable. */});
