const types = ["car", "truck", "bus"];
const labels = {car: "Car 小客車 / SUV", truck: "Truck 貨車 / 聯結車", bus: "Bus 大型載客車"};

function value(values, key) { return values?.[key] || 0; }
function streamBlock(key, stream) {
  const current = types.map(type => `<tr><td><i class="dot ${type}"></i>${labels[type]}</td><td>${value(stream.current, type)}</td><td>${value(stream.passed, type)}</td></tr>`).join("");
  return `<article class="data-card"><div class="data-title"><div><p>${key === "a" ? "STREAM A" : "STREAM B"}</p><h3>${stream.title}</h3></div><strong>${stream.passed_total}</strong></div><p class="source">${stream.source}${stream.error ? ` · ${stream.error}` : ""}</p><div class="metrics"><span>目前偵測 <b>${stream.current_total}</b></span><span>推論 FPS <b>${stream.fps}</b></span><span>下行/上行 <b>${value(stream.direction,"down")} / ${value(stream.direction,"up")}</b></span></div><table><thead><tr><th>車種</th><th>畫面中</th><th>累積通過</th></tr></thead><tbody>${current}</tbody></table></article>`;
}
async function refresh() {
  try {
    const response = await fetch("/api/status", {cache: "no-store"});
    const data = await response.json();
    document.getElementById("comparison-grid").innerHTML = streamBlock("a", data.streams.a) + streamBlock("b", data.streams.b);
    ["a", "b"].forEach(key => { const badge = document.getElementById(`badge-${key}`); badge.textContent = data.streams[key].status; badge.className = `badge ${data.streams[key].status === "ONLINE" ? "online" : ""}`; });
    document.getElementById("updated").textContent = `最後更新 ${new Date(data.generated_at).toLocaleTimeString("zh-TW")}`;
  } catch (_) { document.getElementById("updated").textContent = "等待伺服器回應"; }
}
document.getElementById("reset").addEventListener("click", async () => { await fetch("/api/reset", {method: "POST"}); refresh(); });
refresh(); setInterval(refresh, 750);
