(() => {
  const toastEl = document.getElementById("copy-toast");

  function showToast(msg) {
    if (!toastEl) return;
    toastEl.textContent = msg;
    setTimeout(() => {
      if (toastEl.textContent === msg) toastEl.textContent = "";
    }, 2400);
  }

  async function copyText(text) {
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      const ta = document.createElement("textarea");
      ta.value = text;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      document.body.removeChild(ta);
    }
    showToast("Copied to clipboard");
  }

  document.querySelectorAll("[data-copy-target]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = document.getElementById(btn.dataset.copyTarget);
      if (target) copyText(target.textContent.trim());
    });
  });

  // 1. Method 5-stage switcher
  const METHOD_DATA = {
    pipeline: {
      img: "./static/images/GSO-Net.jpg",
      title: "Unified Residual Geometric Image Pipeline & Coarse-to-Fine Refinement",
      desc: "All three tasks share one ResUNet backbone operating on (64, 64, 3) normalized grid coordinates. For Flattening (blue), the output branch predicts 2D offsets added to a uniform Flatten-Init plane. For Developable Optimization (yellow) and Denoising (green), the network outputs a residual displacement added to the input grid, with an optional second fine pass (Net-F) for high-curvature surfaces.",
      summary: "Released architecture (new_model.py): ResUNet / ResUNet_flat with 4-level skip connections (nc=[16,32,64,128], 4 IMDB blocks per level, 2.82M parameters).",
    },
    duality: {
      img: "./static/images/grid-image.png",
      title: "Lossless Grid ↔ Geometric Image Duality & 50× Precision Requirement",
      desc: "Regular M×N quadrilateral grids naturally share the 2D array topology of multi-channel images. Encoding vertex (X, Y, Z) coordinates directly into FP32 pixels eliminates triangulation resampling loss. Because smooth 64×64 surfaces require ~1/12,500 spatial fidelity—50× tighter than 8-bit image quantization (1/256)—we pair point-cloud sphere normalization with residual displacement prediction.",
      summary: "Zero topology overhead: bijective O(1) mapping between 64×64 quad vertices and 3×64×64 tensors preserves connectivity identically.",
    },
    kernels: {
      img: "./static/images/kernel.jpg",
      title: "Constant Convolution Kernels for Gaussian Curvature, Fairness & Isometry",
      desc: "GSO-Net expresses discrete differential geometry priors as fixed constant kernels: six 3×3 kernels W_gc1..W_gc6 extract radial edge vectors to compute discrete Meyer Gaussian curvature loss_gc, a 3×3 Laplacian kernel W_fair enforces collinearity smoothness, and two 2×2 diagonal kernels W_iso1, W_iso2 measure quad diagonal isometry (with curvature weight w_iso = 1 - norm(|k_G|) for Net-W).",
      summary: "Self-supervised geometry objectives allow Net-CF and Net-W to generalize without ground-truth labels and beat TNO on high-curvature meshes.",
    },
    dataset: {
      img: "./static/images/dataset-sample.jpg",
      title: "10,401-Surface Curvature-Stratified Corpus & Orthogonal Augmentation",
      desc: "Constructed via 3D Bezier control lattices with uniform sub-region sampling and stratified screening across K_P(M), K_N(M), K_A(M), and boundary-length variance sigma^2 (8,320 train / 2,081 test). Online augmentation applies orthogonal rotations (strictly shape-preserving) and subtle affine shears while rejecting extreme random affine distortions.",
      summary: "Also includes Dataset_opt2 generated from Net-C outputs specifically to train the Fine refinement stage (Net-F) in the Net-CF cascade.",
    },
    training: {
      img: "./static/images/network-loss-size.png",
      title: "Two-Stage Training Curriculum & Architecture Pareto Sweet Spot",
      desc: "Training directly from random initialization with competing curvature and proximity terms causes gradient instability. Stage 1 pretrains on identity reconstruction (w_in=1, w_fair=1, w_gc=0) using pretrained_auto_en-de.pth; Stage 2 introduces curvature/isometry loss with exponential proximity decay w_in = exp(-sigma * epoch / E) (sigma=3 for Net-C, sigma=4 for Net-S), gradient clipping, AdamW (lr=1e-4), batch size 256.",
      summary: "Architecture Pareto sweep confirms nc=[16,32,64,128], nb=4 (2.82M params) reaches near-asymptotic loss before 32X parameter bloat.",
    },
  };

  const methodImg = document.getElementById("method-img");
  const methodTitle = document.getElementById("method-title");
  const methodDesc = document.getElementById("method-desc");
  const methodSummary = document.getElementById("method-summary");

  document.querySelectorAll("[data-method]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-method]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const info = METHOD_DATA[btn.dataset.method];
      if (!info) return;
      if (methodImg) methodImg.src = info.img;
      if (methodTitle) methodTitle.textContent = info.title;
      if (methodDesc) methodDesc.textContent = info.desc;
      if (methodSummary) methodSummary.textContent = info.summary;
    });
  });

  // 2. Quantitative Analysis 4-tab switcher
  document.querySelectorAll("[data-analysis-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const targetId = btn.dataset.analysisTab;
      document.querySelectorAll("[data-analysis-tab]").forEach((b) => b.classList.toggle("active", b === btn));
      document.querySelectorAll("[data-analysis-pane]").forEach((pane) => {
        pane.classList.toggle("hidden", pane.dataset.analysisPane !== targetId);
      });
    });
  });

  // 3. Qualitative Visual Gallery (6 tabs including full-res paper & supp grids)
  const GALLERY_DATA = {
    dev_fig7: {
      img: "./static/images/multi-develop_few_full-heatmap.jpg",
      cap: "Paper Fig. 7 — Developable Surface Optimization across complexity levels: (a) Raw input, (b) TNO, (c) Net-S, (d) Net-C, (e) Net-CF. Lighter heatmap shading on Net-CF indicates dramatically lower shape deviation d_H compared with TNO.",
    },
    flat_fig8: {
      img: "./static/images/multi-unfold_few_full-heatmap.jpg",
      cap: "Paper Fig. 8 — Surface Flattening comparison with per-quad isometric distortion heatmaps: (a) Raw 3D input, (b) Flatten-Init, (c) TNO, (d) Net, (e) Net-W (combining crisp boundary contouring with minimal interior distortion).",
    },
    den_fig9: {
      img: "./static/images/multi-denosie_few_full.jpg",
      cap: "Paper Fig. 9 — Surface Denoising stress test from σ=0.001 to σ=0.015 (noise approaching 1/64 grid spacing): (A) Noisy inputs, (B) GSO-Net denoised surfaces recovering clean smoothness across all noise magnitudes.",
    },
    supp_dev: {
      img: "./static/images/supple-develop.jpg",
      cap: "Supplementary Fig. 5 — Extended graded-curvature Developable comparison (top to bottom: increasing K_A(M)). Net-CF maintains faithful global proportions on complex hyperbolic surfaces where TNO drifts substantially.",
    },
    supp_flat: {
      img: "./static/images/supple-unfold.jpg",
      cap: "Supplementary Fig. 6 — Extended graded-curvature Flattening comparison: (a) Input, (b) Init, (c) TNO, (d) Net, (e) Net-W across increasing Gaussian curvature K_A(M).",
    },
    supp_den: {
      img: "./static/images/supple-denosie.jpg",
      cap: "Supplementary Fig. 7 — Additional Surface Denoising test samples across σ ∈ {0.001, 0.005, 0.010, 0.015}.",
    },
  };

  const gfigImg = document.getElementById("gfig-img");
  const gfigCap = document.getElementById("gfig-cap");
  document.querySelectorAll("[data-gfig]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-gfig]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const info = GALLERY_DATA[btn.dataset.gfig];
      if (!info) return;
      if (gfigImg) gfigImg.src = info.img;
      if (gfigCap) gfigCap.textContent = info.cap;
    });
  });

  // 4. Model Zoo filter pills + "Try in 3D Studio" deep jump
  document.querySelectorAll("[data-zoo-filter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const f = btn.dataset.zooFilter;
      document.querySelectorAll("[data-zoo-filter]").forEach((b) => b.classList.toggle("active", b === btn));
      document.querySelectorAll("#zoo-tbody tr[data-zoo-task]").forEach((row) => {
        row.classList.toggle("hidden", f !== "all" && row.dataset.zooTask !== f);
      });
    });
  });

  document.querySelectorAll("[data-jump-studio]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const task = btn.dataset.jumpStudio;
      const method = btn.dataset.jumpMethod || "";
      const sigma = btn.dataset.jumpSigma || "";
      document.getElementById("studio")?.scrollIntoView({ behavior: "smooth" });
      if (window.__gsonetStudio) {
        window.__gsonetStudio.selectFromExternal(task, method, sigma);
      }
    });
  });

  // 5. CLI Code Snippets
  const CODE_SNIPPETS = {
    setup: `git clone https://github.com/chaoyunwang/GSO-Net.git
cd GSO-Net
conda create -n gsonet python=3.10 -y && conda activate gsonet
pip install torch numpy scipy pywavefront onnx onnxruntime`,
    infer: `# Single-pass Developable (Net-S) or Coarse-to-Fine Cascade (Net-CF)
python test.py --task Developable \\
  --model_path ../Task-pretrained_model/Developable/Developable_Net-C.pth \\
  --input_dir ../Dataset/test/ --output_dir ../Task-test_result/Developable/Net-C

python test.py --task Developable \\
  --model_path ../Task-pretrained_model/Developable/Developable_Net-F.pth \\
  --input_dir ../Task-test_result/Developable/Net-C \\
  --output_dir ../Task-test_result/Developable/Net-CF`,
    onnx: `# Export all available PyTorch (.pth) weights to opset-14 ONNX + ORT parity verification
python scripts/export_onnx.py --all --verify \\
  --out-dir chaoyunwang.github.io/GSO-Net/static/models/onnx

# Single-checkpoint export for Flatten (2-channel output ResUNet_flat)
python scripts/export_onnx.py --checkpoint Task-pretrained_model/Flatten/Flatten_Net-W.pth \\
  --output Flatten_Net-W.onnx --arch resunet_flat --verify`,
    train: `# Stage 2 training from identity pretraining weights (bs=256, lr=1e-4, AdamW)
python main.py --task Developable --root_dir ../Dataset \\
  --pretrain_model ./pretrained/pretrained_auto_en-de.pth \\
  --output_dir ../Developable/ --num_epochs 8000 --lr 1e-4 --batch_size 256

# Surface Flattening & Denoising
python main.py --task Flatten --root_dir ../Dataset --output_dir ../Flatten/ --num_epochs 1000
python main.py --task Denoise --root_dir ../Dataset --pretrain_model ./pretrained/pretrained_auto_en-de.pth`,
    eval: `# Compute discrete Meyer Gaussian curvature K_A, K_A-r-a, Hausdorff d_H-a, and loss_iso-cell
python evaluate_metric.py`,
  };

  const codeEl = document.getElementById("code-snippet");
  document.querySelectorAll("[data-code]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-code]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const snippet = CODE_SNIPPETS[btn.dataset.code];
      if (snippet && codeEl) codeEl.textContent = snippet;
    });
  });

  const copyCodeBtn = document.getElementById("copy-code-btn");
  if (copyCodeBtn && codeEl) {
    copyCodeBtn.addEventListener("click", () => copyText(codeEl.textContent));
  }

  // 6. Lightbox modal for zoomable figures
  const lb = document.getElementById("lightbox");
  const lbImg = document.getElementById("lightbox-img");
  const lbClose = document.getElementById("lightbox-close");

  function openLightbox(src, alt) {
    if (!lb || !lbImg) return;
    lbImg.src = src;
    lbImg.alt = alt || "";
    lb.classList.remove("hidden");
  }

  function closeLightbox() {
    if (!lb) return;
    lb.classList.add("hidden");
  }

  document.querySelectorAll("img.zoomable").forEach((img) => {
    img.addEventListener("click", () => openLightbox(img.src, img.alt));
  });
  if (lbClose) lbClose.addEventListener("click", closeLightbox);
  if (lb) lb.addEventListener("click", (e) => {
    if (e.target === lb) closeLightbox();
  });
  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeLightbox();
  });
})();
