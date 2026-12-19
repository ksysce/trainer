// Небольшая полносвязная нейросеть (MLP) без зависимостей: обучается прямо в браузере
// на истории ваших ответов и предсказывает вероятность ошибки.
import { mulberry32 } from './util.js';

export class MLP {
  constructor(sizes, seed = 7) {
    this.sizes = sizes;
    const rnd = mulberry32(seed);
    this.W = []; this.b = []; this.mW = []; this.vW = []; this.mb = []; this.vb = [];
    for (let l = 0; l < sizes.length - 1; l++) {
      const nin = sizes[l], nout = sizes[l + 1];
      const w = new Float32Array(nin * nout);
      const sd = Math.sqrt(2 / nin);
      for (let i = 0; i < w.length; i++) w[i] = (rnd() + rnd() + rnd() - 1.5) * 2 * sd; // ≈ нормальное
      this.W.push(w); this.b.push(new Float32Array(nout));
      this.mW.push(new Float32Array(w.length)); this.vW.push(new Float32Array(w.length));
      this.mb.push(new Float32Array(nout)); this.vb.push(new Float32Array(nout));
    }
    this.t = 0;
  }

  _forward(x) {
    const L = this.sizes.length - 1;
    const acts = [x];
    let a = x;
    for (let l = 0; l < L; l++) {
      const nin = this.sizes[l], nout = this.sizes[l + 1], W = this.W[l], b = this.b[l];
      const z = new Float32Array(nout);
      for (let o = 0; o < nout; o++) {
        let s = b[o]; const base = o * nin;
        for (let i = 0; i < nin; i++) s += W[base + i] * a[i];
        z[o] = l < L - 1 ? (s > 0 ? s : 0.01 * s) : 1 / (1 + Math.exp(-s));
      }
      acts.push(z); a = z;
    }
    return acts;
  }

  predict(x) { const a = this._forward(x); return a[a.length - 1][0]; }

  /** Одна эпоха мини-батчей Adam. samples: [{x:Float32Array, y:0|1, w?:number}] */
  trainEpoch(samples, { lr = 0.01, l2 = 1e-3, batch = 32, rnd = Math.random } = {}) {
    const L = this.sizes.length - 1;
    const order = samples.map((_, i) => i);
    for (let i = order.length - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [order[i], order[j]] = [order[j], order[i]]; }
    let loss = 0;
    for (let s0 = 0; s0 < order.length; s0 += batch) {
      const gW = this.W.map((w) => new Float32Array(w.length));
      const gb = this.b.map((b) => new Float32Array(b.length));
      const end = Math.min(order.length, s0 + batch);
      for (let k = s0; k < end; k++) {
        const smp = samples[order[k]], wt = smp.w ?? 1;
        const acts = this._forward(smp.x);
        const p = acts[L][0];
        loss += -wt * (smp.y * Math.log(p + 1e-7) + (1 - smp.y) * Math.log(1 - p + 1e-7));
        let delta = new Float32Array([(p - smp.y) * wt]);
        for (let l = L - 1; l >= 0; l--) {
          const nin = this.sizes[l], nout = this.sizes[l + 1], a = acts[l], W = this.W[l];
          const nd = l > 0 ? new Float32Array(nin) : null;
          for (let o = 0; o < nout; o++) {
            const d = delta[o]; if (d === 0) continue;
            gb[l][o] += d; const base = o * nin;
            for (let i = 0; i < nin; i++) {
              gW[l][base + i] += d * a[i];
              if (nd) nd[i] += W[base + i] * d;
            }
          }
          if (nd) for (let i = 0; i < nin; i++) nd[i] *= acts[l][i] > 0 ? 1 : 0.01;
          delta = nd;
        }
      }
      const n = end - s0;
      this.t++;
      const b1 = 0.9, b2 = 0.999, c1 = 1 - Math.pow(b1, this.t), c2 = 1 - Math.pow(b2, this.t);
      for (let l = 0; l < L; l++) {
        for (const [P, G, M, V, reg] of [[this.W[l], gW[l], this.mW[l], this.vW[l], l2], [this.b[l], gb[l], this.mb[l], this.vb[l], 0]]) {
          for (let i = 0; i < P.length; i++) {
            const g = G[i] / n + reg * P[i];
            M[i] = b1 * M[i] + (1 - b1) * g; V[i] = b2 * V[i] + (1 - b2) * g * g;
            P[i] -= lr * (M[i] / c1) / (Math.sqrt(V[i] / c2) + 1e-8);
          }
        }
      }
    }
    return loss / samples.length;
  }

  toJSON() {
    const r = (a) => Array.from(a, (v) => Math.round(v * 1e5) / 1e5);
    return { sizes: this.sizes, W: this.W.map(r), b: this.b.map(r) };
  }

  static fromJSON(o) {
    const m = new MLP(o.sizes, 1);
    m.W = o.W.map((a) => Float32Array.from(a)); m.b = o.b.map((a) => Float32Array.from(a));
    return m;
  }
}
