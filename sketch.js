const m = 3;
const omega = 50;
const T_END = 200;
const SQ2 = Math.SQRT2;
const W = [];
for (let k = 0; k < 2 * m; k++) W.push(k < m ? 0 : omega);

function sinc(z) {
  return Math.abs(z) < 1e-8 ? 1 - z * z / 6 : Math.sin(z) / z;
}

// q_{2i-1} = (x_i - x_{m+i})/sqrt2, q_{2i} = (x_i + x_{m+i})/sqrt2, with q_0 = q_{2m+1} = 0
function toPhysical(x) {
  const Q = new Array(2 * m + 2).fill(0);
  for (let i = 0; i < m; i++) {
    Q[2 * i + 1] = (x[i] - x[m + i]) / SQ2;
    Q[2 * i + 2] = (x[i] + x[m + i]) / SQ2;
  }
  return Q;
}

// g = -grad U(x), with U = sum_{i=0}^{m} (q_{2i+1} - q_{2i})^4
function softForce(x) {
  const Q = toPhysical(x);
  const dU = new Array(2 * m + 2).fill(0);
  for (let i = 0; i <= m; i++) {
    const d = Q[2 * i + 1] - Q[2 * i];
    const f = 4 * d * d * d;
    dU[2 * i + 1] += f;
    dU[2 * i] -= f;
  }
  const gx = new Array(2 * m);
  for (let i = 0; i < m; i++) {
    const a = dU[2 * i + 1];
    const b = dU[2 * i + 2];
    gx[i] = -(a + b) / SQ2;
    gx[m + i] = -(b - a) / SQ2;
  }
  return gx;
}

function fullForce(x) {
  const gx = softForce(x);
  for (let k = 0; k < 2 * m; k++) gx[k] -= W[k] * W[k] * x[k];
  return gx;
}

function energy(x, y) {
  const Q = toPhysical(x);
  let H = 0;
  for (let k = 0; k < 2 * m; k++) H += 0.5 * y[k] * y[k] + 0.5 * W[k] * W[k] * x[k] * x[k];
  for (let i = 0; i <= m; i++) H += (Q[2 * i + 1] - Q[2 * i]) ** 4;
  return H;
}

// I_j = (y_{m+j}^2 + omega^2 x_{m+j}^2) / 2
function oscEnergies(x, y) {
  const I = [];
  for (let j = 0; j < m; j++) I.push(0.5 * (y[m + j] ** 2 + omega * omega * x[m + j] ** 2));
  return I;
}

class Sim {
  constructor(method, hw) {
    this.method = method;
    this.h = hw / omega;
    this.C = W.map((w) => Math.cos(this.h * w));
    this.S = W.map((w) => sinc(this.h * w));
    this.x = new Array(2 * m).fill(0);
    this.y = new Array(2 * m).fill(0);
    this.x[0] = 1; this.y[0] = 1;
    this.x[m] = 1 / omega; this.y[m] = 1;
    this.g = method === "verlet" ? fullForce(this.x) : softForce(this.x);
    this.t = 0;
    this.H0 = energy(this.x, this.y);
    this.hist = [];
    this.blown = false;
    this.record();
  }

  stepVerlet() {
    const h = this.h;
    const yh = this.y.map((v, k) => v + 0.5 * h * this.g[k]);
    this.x = this.x.map((v, k) => v + h * yh[k]);
    this.g = fullForce(this.x);
    this.y = yh.map((v, k) => v + 0.5 * h * this.g[k]);
  }

  // Hairer-Lubich filters: psi = sinc^2, phi = 1, psi0 = cos*sinc, psi1 = sinc
  stepTrig() {
    const { h, C, S } = this;
    const xn = this.x, yn = this.y, gn = this.g;
    this.x = xn.map((v, k) => C[k] * v + h * S[k] * yn[k] + 0.5 * h * h * S[k] * S[k] * gn[k]);
    this.g = softForce(this.x);
    this.y = yn.map((v, k) => -W[k] * Math.sin(h * W[k]) * xn[k] + C[k] * v
      + 0.5 * h * (C[k] * S[k] * gn[k] + S[k] * this.g[k]));
  }

  advance(dt) {
    if (this.blown || this.t >= T_END) return;
    const n = Math.ceil(dt / this.h);
    for (let s = 0; s < n && this.t < T_END; s++) {
      if (this.method === "verlet") this.stepVerlet(); else this.stepTrig();
      this.t += this.h;
    }
    if (!this.x.every(Number.isFinite)) this.blown = true;
    this.record();
  }

  record() {
    const I = oscEnergies(this.x, this.y);
    this.hist.push({
      t: this.t, I, Isum: I[0] + I[1] + I[2],
      Herr: (energy(this.x, this.y) - this.H0) / this.H0,
    });
  }
}

// p5
const COLORS = ["#ff6b6b", "#4dabf7", "#51cf66"];
const PANEL_H = 330;
let sims, hwSlider, speedSlider;

function setup() {
  createCanvas(900, 2 * PANEL_H + 10);
  textFont("monospace");
  const yc = 2 * PANEL_H + 25;

  createSpan("h*omega ").position(20, yc);
  hwSlider = createSlider(0.05, 3, 1.5, 0.05);
  hwSlider.position(90, yc);
  hwSlider.input(reset);

  createSpan("speed ").position(260, yc);
  speedSlider = createSlider(0.05, 2, 0.4, 0.05);
  speedSlider.position(315, yc);

  createButton("restart").position(480, yc).mousePressed(reset);
  reset();
}

function reset() {
  const hw = hwSlider.value();
  sims = [
    { sim: new Sim("verlet", hw), name: "Stormer-Verlet" },
    { sim: new Sim("trig", hw), name: "Trigonometric (Hairer-Lubich)" },
  ];
}

function draw() {
  background(20);
  sims.forEach((s, i) => {
    s.sim.advance(speedSlider.value());
    drawPanel(s.sim, s.name, i * PANEL_H);
  });
  stroke(60);
  line(0, PANEL_H, width, PANEL_H);
}

function drawPanel(sim, name, top) {
  noStroke();
  fill(240);
  textSize(15);
  textAlign(LEFT, TOP);
  text(name, 20, top + 10);
  drawChain(sim, top + 65);
  drawPlot(sim, top + 115, top + 300);
  drawInfo(sim, top);
}

function drawChain(sim, yc) {
  const Q = toPhysical(sim.x);
  const I = oscEnergies(sim.x, sim.y);
  const L = width / (2 * m + 1);
  const amp = 25;
  const px = (k) => k * L + (sim.blown ? 0 : amp * Q[k]);

  stroke(150);
  strokeWeight(4);
  line(2, yc - 25, 2, yc + 25);
  line(width - 2, yc - 25, width - 2, yc + 25);

  for (let k = 0; k <= 2 * m; k++) {
    const a = px(k);
    const b = k === 2 * m ? width : px(k + 1);
    if (k % 2 === 0) {
      drawCoil(a, b, yc);
    } else {
      const j = (k - 1) / 2;
      const c = color(COLORS[j]);
      c.setAlpha(60 + 195 * constrain(I[j] || 0, 0, 1));
      stroke(c);
      strokeWeight(10);
      line(a, yc, b, yc);
    }
  }

  noStroke();
  fill(230);
  for (let k = 1; k <= 2 * m; k++) circle(px(k), yc, 20);
}

function drawCoil(a, b, yc) {
  stroke(120);
  strokeWeight(1.5);
  noFill();
  beginShape();
  const n = 14;
  for (let i = 0; i <= n; i++) {
    const off = i === 0 || i === n ? 0 : (i % 2 ? 7 : -7);
    vertex(lerp(a, b, i / n), yc + off);
  }
  endShape();
}

function drawPlot(sim, yTop, yBot) {
  const x0 = 60, x1 = width - 90;
  const sx = (tt) => map(tt, 0, T_END, x0, x1);
  const sy = (v) => map(constrain(v, 0, 1.3), 0, 1.3, yBot, yTop);

  stroke(80);
  strokeWeight(1);
  line(x0, yBot, x1, yBot);
  line(x0, yBot, x0, yTop);
  noStroke();
  fill(160);
  textSize(11);
  textAlign(CENTER, TOP);
  for (let tt = 0; tt <= T_END; tt += 50) text(tt, sx(tt), yBot + 4);
  textAlign(RIGHT, CENTER);
  for (let v = 0; v <= 1; v += 0.5) text(v.toFixed(1), x0 - 6, sy(v));

  noFill();
  for (let j = 0; j < m; j++) {
    stroke(COLORS[j]);
    strokeWeight(1.5);
    beginShape();
    for (const p of sim.hist) if (Number.isFinite(p.I[j])) vertex(sx(p.t), sy(p.I[j]));
    endShape();
  }
  stroke(240);
  strokeWeight(2);
  beginShape();
  for (const p of sim.hist) if (Number.isFinite(p.Isum)) vertex(sx(p.t), sy(p.Isum));
  endShape();

  noStroke();
  textSize(13);
  textAlign(LEFT, CENTER);
  for (let j = 0; j < m; j++) {
    fill(COLORS[j]);
    text(`I${j + 1}`, x1 + 20, yTop + 15 + 18 * j);
  }
  fill(240);
  text("I", x1 + 20, yTop + 15 + 18 * m);
}

function drawInfo(sim, top) {
  const last = sim.hist[sim.hist.length - 1];
  noStroke();
  fill(200);
  textSize(12);
  textAlign(RIGHT, TOP);
  const herr = Number.isFinite(last.Herr) ? last.Herr.toExponential(2) : "-";
  text(`t = ${sim.t.toFixed(1)}   h*omega = ${(sim.h * omega).toFixed(2)}   rel. error in H = ${herr}`,
    width - 20, top + 12);
  if (sim.blown) {
    fill(255, 80, 80);
    textSize(16);
    textAlign(CENTER, CENTER);
    text("unstable (Verlet needs h*omega < 2)", width / 2, top + 200);
  }
}
