(function () {
  const liveCanvas = document.getElementById("liveChart");
  if (!liveCanvas) return;

  const labels = [];
  const temps = [];
  const hums = [];
  const lights = [];
  const chart = new Chart(liveCanvas, {
    type: "line",
    data: {
      labels,
      datasets: [
        { label: "Temperature °C", data: temps, borderWidth: 2, tension: .35 },
        { label: "Humidity %", data: hums, borderWidth: 2, tension: .35 },
        { label: "Light / 10", data: lights, borderWidth: 2, tension: .35 }
      ]
    },
    options: {
      responsive: true,
      animation: false,
      plugins: { legend: { labels: { boxWidth: 10, font: { size: 10 } } } },
      scales: { x: { ticks: { font: { size: 9 } } }, y: { ticks: { font: { size: 9 } } } }
    }
  });

  async function refresh() {
    try {
      const response = await fetch("/api/live");
      if (!response.ok) return;
      const data = await response.json();
      const s = data.sample;
      labels.push(data.timestamp);
      temps.push(Number(s.temperature.toFixed(1)));
      hums.push(Number(s.humidity.toFixed(1)));
      lights.push(Number((s.light / 10).toFixed(1)));
      if (labels.length > 15) {
        labels.shift(); temps.shift(); hums.shift(); lights.shift();
      }
      chart.update();
      const set = (id, value) => {
        const el = document.getElementById(id);
        if (el) el.textContent = value;
      };
      set("temperature", s.temperature.toFixed(1) + " °C");
      set("humidity", s.humidity.toFixed(1) + " %");
      set("light", Math.round(s.light) + (idExists("motion") ? "" : " ADC"));
      set("motion", s.motion_magnitude.toFixed(2));
      set("dash-status", data.label);
      set("dash-trust", data.trust.overall + "%");
      set("prediction-label", data.label);
      set("confidence", (data.confidence * 100).toFixed(1) + "%");
    } catch (e) {
      // Keep the last displayed values if a polling request fails.
    }
  }
  function idExists(id) { return !!document.getElementById(id); }
  refresh();
  setInterval(refresh, 4000);
})();
