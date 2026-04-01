# ─── dashboard.py ─────────────────────────────────────────────
# Simple Flask dashboard. Run alongside live.py:
#   Terminal 1:  python live.py
#   Terminal 2:  python dashboard.py
# Then open http://localhost:5050

from flask import Flask, jsonify
from flask import Response
import json, os
from datetime import datetime

app = Flask(__name__)

HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Nifty OI Trader</title>
<style>
  *{margin:0;padding:0;box-sizing:border-box}
  body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;
       background:#0f1117;color:#e2e8f0;min-height:100vh;padding:20px}
  h1{font-size:20px;font-weight:600;color:#fff;margin-bottom:4px}
  .sub{font-size:13px;color:#64748b;margin-bottom:24px}
  .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;margin-bottom:20px}
  .card{background:#1e2130;border:1px solid #2d3148;border-radius:10px;padding:16px}
  .card-label{font-size:11px;color:#64748b;text-transform:uppercase;letter-spacing:.06em;margin-bottom:6px}
  .card-val{font-size:26px;font-weight:600;color:#fff}
  .card-val.green{color:#22c55e}.card-val.red{color:#ef4444}.card-val.blue{color:#60a5fa}
  .card-val.amber{color:#f59e0b}
  .section{background:#1e2130;border:1px solid #2d3148;border-radius:10px;
           padding:20px;margin-bottom:16px}
  .section-title{font-size:13px;font-weight:600;color:#94a3b8;
                 text-transform:uppercase;letter-spacing:.06em;margin-bottom:14px}
  .trade-open{background:#162032;border:1px solid #1d4ed8;border-radius:10px;
              padding:20px;margin-bottom:16px}
  .trade-title{font-size:15px;font-weight:600;color:#60a5fa;margin-bottom:12px}
  .row{display:flex;justify-content:space-between;padding:6px 0;
       border-bottom:1px solid #1e2130;font-size:13px}
  .row:last-child{border:none}
  .row-key{color:#64748b}.row-val{color:#e2e8f0;font-weight:500}
  .levels{display:grid;grid-template-columns:1fr 1fr;gap:8px;font-size:13px}
  .lvl{background:#151a28;border-radius:6px;padding:10px}
  .lvl-lbl{color:#64748b;font-size:11px;margin-bottom:2px}
  .lvl-val{font-weight:600}
  table{width:100%;border-collapse:collapse;font-size:13px}
  th{text-align:left;color:#64748b;font-weight:500;font-size:11px;
     text-transform:uppercase;letter-spacing:.05em;padding:8px 0;
     border-bottom:1px solid #2d3148}
  td{padding:8px 4px;border-bottom:1px solid #161b27}
  tr:last-child td{border:none}
  .badge{display:inline-block;padding:2px 8px;border-radius:4px;
         font-size:11px;font-weight:600}
  .badge.win{background:#14532d;color:#22c55e}
  .badge.loss{background:#450a0a;color:#ef4444}
  .badge.open{background:#1e3a8a;color:#60a5fa}
  .no-trade{color:#475569;font-size:14px;text-align:center;padding:20px}
  .dot{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:6px}
  .dot.live{background:#22c55e;animation:pulse 1.5s infinite}
  @keyframes pulse{0%,100%{opacity:1}50%{opacity:.4}}
  .sl-bar{height:6px;background:#1e2130;border-radius:3px;margin-top:6px;overflow:hidden}
  .sl-fill{height:100%;border-radius:3px;transition:width .5s}
  .ts{font-size:11px;color:#334155;margin-top:2px}
  footer{text-align:center;font-size:11px;color:#334155;margin-top:24px}
</style>
</head>
<body>
<h1><span class="dot live"></span>Nifty OI Trader</h1>
<div class="sub" id="last-update">Connecting...</div>

<div class="grid" id="stats-grid">
  <div class="card"><div class="card-label">Total trades</div><div class="card-val blue" id="s-total">—</div></div>
  <div class="card"><div class="card-label">Win rate</div><div class="card-val" id="s-wr">—</div></div>
  <div class="card"><div class="card-label">Total P&L</div><div class="card-val" id="s-pnl">—</div></div>
  <div class="card"><div class="card-label">Max profit</div><div class="card-val green" id="s-maxp">—</div></div>
  <div class="card"><div class="card-label">Max loss</div><div class="card-val red" id="s-maxl">—</div></div>
  <div class="card"><div class="card-label">Max drawdown</div><div class="card-val amber" id="s-dd">—</div></div>
  <div class="card"><div class="card-label">Nifty spot</div><div class="card-val" id="s-spot">—</div></div>
  <div class="card"><div class="card-label">India VIX</div><div class="card-val" id="s-vix">—</div></div>
</div>

<div id="open-trade-section"></div>

<div class="section">
  <div class="section-title">OI levels</div>
  <div class="levels" id="levels-grid">
    <div class="lvl"><div class="lvl-lbl">Call wall</div><div class="lvl-val" id="l-cwall">—</div></div>
    <div class="lvl"><div class="lvl-lbl">Put wall</div><div class="lvl-val" id="l-pwall">—</div></div>
    <div class="lvl"><div class="lvl-lbl">Max pain</div><div class="lvl-val" id="l-mp">—</div></div>
    <div class="lvl"><div class="lvl-lbl">PCR</div><div class="lvl-val" id="l-pcr">—</div></div>
    <div class="lvl"><div class="lvl-lbl">IV skew</div><div class="lvl-val" id="l-ivsk">—</div></div>
    <div class="lvl"><div class="lvl-lbl">ATM</div><div class="lvl-val" id="l-atm">—</div></div>
  </div>
</div>

<div class="section">
  <div class="section-title">Trade history</div>
  <table id="trade-table">
    <thead>
      <tr>
        <th>Time</th><th>Strike</th><th>Entry</th><th>Exit</th>
        <th>SL%</th><th>Tgt%</th><th>P&L%</th><th>Reason</th>
      </tr>
    </thead>
    <tbody id="trade-body"></tbody>
  </table>
  <div class="no-trade" id="no-trades" style="display:none">No trades yet today</div>
</div>

<footer>Auto-refreshes every 5 seconds &nbsp;·&nbsp; 1 trade/day &nbsp;·&nbsp; Buy only</footer>

<script>
async function refresh(){
  try{
    const r=await fetch('/state');
    const d=await r.json();
    document.getElementById('last-update').textContent=
      'Last update: '+d.timestamp+' · Spot: '+d.spot;

    // Stats
    const s=d.stats||{};
    set('s-total', s.total||0);
    const wr=s.win_rate||0;
    el('s-wr').textContent=(s.total?wr+'%':'—');
    el('s-wr').className='card-val '+(wr>=55?'green':wr>=45?'amber':'red');
    const pnl=s.total_pnl_pct||0;
    el('s-pnl').textContent=(s.total?(pnl>0?'+':'')+pnl+'%':'—');
    el('s-pnl').className='card-val '+(pnl>0?'green':'red');
    set('s-maxp', s.max_profit?('+'+s.max_profit+'%'):'—');
    set('s-maxl', s.max_loss?(s.max_loss+'%'):'—');
    set('s-dd', s.max_drawdown?('-'+s.max_drawdown+'%'):'—');
    set('s-spot', d.spot?d.spot.toLocaleString('en-IN'):'—');
    set('s-vix', d.vix?d.vix.toFixed(2):'—');

    // Levels
    const lv=d.levels||{};
    set('l-cwall', lv.call_wall||'—');
    set('l-pwall', lv.put_wall||'—');
    set('l-mp',    lv.max_pain||'—');
    set('l-pcr',   lv.pcr?lv.pcr.toFixed(2):'—');
    set('l-ivsk',  lv.iv_skew!==undefined?lv.iv_skew.toFixed(1):'—');
    set('l-atm',   lv.atm||'—');

    // Open trade
    const t=d.active_trade;
    const sec=document.getElementById('open-trade-section');
    if(t){
      const profit_pct=((t.entry_price)>0?
        ((t.entry_price-t.sl_price)/t.entry_price*100):0).toFixed(1);
      sec.innerHTML=`
        <div class="trade-open">
          <div class="trade-title">Open trade — <span class="badge open">${t.option_type} ${t.strike}</span></div>
          <div class="row"><span class="row-key">Entry price</span><span class="row-val">₹${t.entry_price}</span></div>
          <div class="row"><span class="row-key">SL price</span><span class="row-val" style="color:#ef4444">₹${t.trail_sl||t.sl_price} <span style="font-size:11px;color:#64748b">(trailing)</span></span></div>
          <div class="row"><span class="row-key">Target</span><span class="row-val" style="color:#22c55e">₹${t.target_price} (+${t.target_pct}%)</span></div>
          <div class="row"><span class="row-key">Max SL</span><span class="row-val">₹${t.sl_price} (-${t.sl_pct}%)</span></div>
          <div class="row"><span class="row-key">Confidence</span><span class="row-val">${(t.confidence*100).toFixed(0)}%</span></div>
          <div class="row"><span class="row-key">Entered at</span><span class="row-val">${t.entry_time}</span></div>
          <div class="row" style="border:none"><span class="row-key">Signal</span>
            <span class="row-val" style="font-size:11px;color:#94a3b8">${t.rationale}</span></div>
        </div>`;
    } else {
      sec.innerHTML='';
    }

    // Trade table
    const trades=(s.trades||[]).slice().reverse();
    const tbody=document.getElementById('trade-body');
    const noTrades=document.getElementById('no-trades');
    if(trades.length===0){
      tbody.innerHTML='';
      noTrades.style.display='block';
    } else {
      noTrades.style.display='none';
      tbody.innerHTML=trades.map(t=>{
        const win=t.pnl_pct>0;
        return `<tr>
          <td>${t.entry_time.slice(11,16)}</td>
          <td><strong>${t.option_type} ${t.strike}</strong></td>
          <td>₹${t.entry_price}</td>
          <td>₹${t.exit_price||'—'}</td>
          <td style="color:#ef4444">-${t.sl_pct}%</td>
          <td style="color:#22c55e">+${t.target_pct}%</td>
          <td><span class="badge ${win?'win':'loss'}">${t.pnl_pct>0?'+':''}${t.pnl_pct}%</span></td>
          <td style="color:#64748b;font-size:11px">${t.exit_reason||'—'}</td>
        </tr>`;
      }).join('');
    }
  }catch(e){
    document.getElementById('last-update').textContent='Waiting for live.py to start...';
  }
}
function el(id){return document.getElementById(id)}
function set(id,val){const e=el(id);if(e)e.textContent=val}
refresh();
setInterval(refresh,5000);
</script>
</body>
</html>"""


@app.route("/")
def index():
    return Response(HTML, mimetype="text/html")


@app.route("/state")
def state():
    path = "logs/state.json"
    if not os.path.exists(path):
        return jsonify({"timestamp": "—", "spot": 0, "vix": 0,
                        "levels": {}, "active_trade": None, "stats": {}})
    with open(path) as f:
        return jsonify(json.load(f))


@app.route("/trades")
def trades():
    path = "logs/trades.json"
    if not os.path.exists(path):
        return jsonify({"history": [], "active": None})
    with open(path) as f:
        return jsonify(json.load(f))


if __name__ == "__main__":
    os.makedirs("logs", exist_ok=True)
    print("Dashboard running at http://localhost:5050")
    app.run(host="0.0.0.0", port=5050, debug=False)
