(() => {
  const toastEl = document.getElementById("copy-toast");
  let toastTimer = null;

  function showToast(msg) {
    if (!toastEl) return;
    toastEl.textContent = msg;
    toastEl.classList.add("is-visible");
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      toastEl.classList.remove("is-visible");
    }, 2600);
  }

  function flashButtonCopied(btn) {
    if (!btn) return;
    if (!btn.dataset.origText) btn.dataset.origText = btn.textContent;
    if (btn.__copyTimer) clearTimeout(btn.__copyTimer);
    btn.textContent = "✓ Copied!";
    btn.classList.add("is-copied");
    btn.__copyTimer = setTimeout(() => {
      btn.textContent = btn.dataset.origText;
      btn.classList.remove("is-copied");
    }, 2200);
  }

  async function copyText(text, triggerBtn = null, label = "Text", fallbackEl = null) {
    let copied = false;
    if (window.isSecureContext && navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      try {
        await navigator.clipboard.writeText(text);
        copied = true;
      } catch {
        copied = false;
      }
    }

    if (!copied) {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.setAttribute("readonly", "");
      ta.style.position = "fixed";
      ta.style.top = "-9999px";
      ta.style.left = "-9999px";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.focus({ preventScroll: true });
      ta.select();
      ta.setSelectionRange(0, text.length);
      try {
        copied = document.execCommand("copy");
      } catch {
        copied = false;
      }
      document.body.removeChild(ta);
    }

    if (copied) {
      flashButtonCopied(triggerBtn);
      showToast(`✓ ${label} copied to clipboard`);
    } else {
      if (fallbackEl && window.getSelection) {
        const range = document.createRange();
        range.selectNodeContents(fallbackEl);
        const sel = window.getSelection();
        sel.removeAllRanges();
        sel.addRange(range);
        fallbackEl.scrollIntoView({ behavior: "smooth", block: "center" });
      }
      showToast("Clipboard blocked — text selected, press Ctrl+C to copy");
    }
  }

  document.querySelectorAll("[data-copy-target]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = document.getElementById(btn.dataset.copyTarget);
      const label = btn.dataset.copyLabel || "BibTeX";
      if (target) copyText(target.textContent.trim(), btn, label, target);
    });
  });

  // 1. Method 6-stage switcher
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
    curvature: {
      img: "./static/images/gauss.jpg",
      title: "Discrete 6-Triangle Gaussian Curvature Stencil on Geometric Images (Paper Fig. 3)",
      desc: "At each interior vertex O(x, y), the 6 neighboring triangles formed by regular grid edges determine interior angles θ_i and triangle areas A_i, yielding discrete Meyer Gaussian curvature k_G(O(x, y)) = (2π − ∑θ_i) / ∑A_i (Eq. 3). Averaging |k_G| defines K_A(M) in Eq. (1) as both our dataset complexity metric and self-supervised developability objective loss_gc.",
      summary: "Zero triangulation ambiguity: fixed grid adjacency turns Meyer's angular-defect curvature into a pure tensorized computation.",
    },
    kernels: {
      img: "./static/images/kernel.jpg",
      title: "Constant Convolution Kernels for Curvature, Fairness & Isometry (Paper Fig. 4)",
      desc: "GSO-Net expresses discrete differential geometry priors as fixed constant kernels: six 3×3 kernels W_gc1..W_gc6 extract radial edge vectors to compute loss_gc (Eq. 4), a 3×3 Laplacian kernel W_fair enforces collinearity fairness loss_fair (Eq. 5), and two 2×2 diagonal kernels W_iso1, W_iso2 measure quad diagonal isometry (with curvature weight w_iso = 1 − norm(|k_G|) in Eq. 13 for Net-W).",
      summary: "Self-supervised geometry objectives allow Net-CF and Net-W to generalize without ground-truth labels and beat TNO on complex meshes.",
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
      desc: "Training directly from random initialization with competing curvature and proximity terms causes gradient instability. Stage 1 pretrains on identity reconstruction (w_in=1, w_fair=1, w_gc=0) using pretrained_auto_en-de.pth; Stage 2 introduces curvature/isometry loss with exponential proximity decay w_in = exp(-sigma * epoch / E) (sigma=3 for Net-C/F, sigma=4 for Net-S), gradient clipping, AdamW (lr=1e-4), batch size 256.",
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

  document.querySelectorAll("[data-jump-method-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const tab = btn.dataset.jumpMethodTab;
      const targetTab = document.querySelector(`[data-method="${tab}"]`);
      if (targetTab) targetTab.click();
      document.getElementById("method")?.scrollIntoView({ behavior: "smooth" });
    });
  });

  // 5. CLI Code Snippets (matching github.com/chaoyunwang/GSO-Net)
  const CODE_SNIPPETS = {
    setup: `git clone https://github.com/chaoyunwang/GSO-Net.git
cd GSO-Net
conda create -n gsonet python=3.10 -y && conda activate gsonet
pip install torch torchvision numpy scipy pywavefront tensorboard`,
    infer: `# Single-mesh inference on sample .obj meshes in ./opt_example/
python inference.py --task Developable --model_path ../Task-pretrained_model/Developable/Developable_Net-C.pth --input_obj ./opt_example/Developable.obj --output_obj ./opt_example/opt-Developable.obj

python inference.py --task Flatten --model_path ../Task-pretrained_model/Flatten/Flatten_Net-W.pth --input_obj ./opt_example/Flatten.obj --output_obj ./opt_example/opt-Flatten.obj

python inference.py --task Denoise --model_path ../Task-pretrained_model/Denoise/Denoise_0.010.pth --input_obj ./opt_example/Denoise.obj --output_obj ./opt_example/opt-Denoise.obj`,
    test: `# Evaluate Net-S, Net-C -> Net-CF (cascade), Flatten, and Denoise on ../Dataset/test/
python test.py --task Developable --model_path ../Task-pretrained_model/Developable/Developable_Net-S.pth --input_dir ../Dataset/test/ --output_dir ../Task-test_result/Developable/Developable_Net-S

python test.py --task Developable --model_path ../Task-pretrained_model/Developable/Developable_Net-C.pth --input_dir ../Dataset/test/ --output_dir ../Task-test_result/Developable/Developable_Net-C
python test.py --task Developable --model_path ../Task-pretrained_model/Developable/Developable_Net-F.pth --input_dir ../Task-test_result/Developable/Developable_Net-C --output_dir ../Task-test_result/Developable/Developable_Net-CF

python test.py --task Flatten --model_path ../Task-pretrained_model/Flatten/Flatten_Net-W.pth --input_dir ../Dataset/test/ --output_dir ../Task-test_result/Flatten/Flatten_Net-W
python test.py --task Denoise --model_path ../Task-pretrained_model/Denoise/Denoise_0.010.pth --input_dir ../Task-test_result/Denoise/evaluate_testset/noise-0.010 --output_dir ../Task-test_result/Denoise/test_result/noise-0.010`,
    train: `# Stage 1 identity pretraining (set weight_2=1.0, weight_4=0.0 in nntools.py)
python main.py --task Developable --root_dir ../Dataset --output_dir ./pretrained/ --num_epochs 1000 --lr 1e-3 --batch_size 256

# Stage 2 Developable optimization (4000 epochs; Net-F trains on Dataset_opt2 from construct_optdataset.py)
python main.py --task Developable --root_dir ../Dataset --pretrain_model ./pretrained/pretrained_auto_en-de.pth --output_dir ../Developable/ --num_epochs 4000 --lr 1e-4 --batch_size 256

# Surface Flattening & Denoising (1000 epochs)
python main.py --task Flatten --root_dir ../Dataset --output_dir ../Flatten/ --num_epochs 1000 --lr 1e-4 --batch_size 256
python main.py --task Denoise --root_dir ../Dataset --pretrain_model ./pretrained/pretrained_auto_en-de.pth --output_dir ../Denoise/ --num_epochs 1000 --lr 1e-4 --batch_size 256`,
    eval: `# Compute Gaussian curvature K_A, K_A-r-a, Hausdorff d_H-a, loss_iso-cell, and normal angle error
python evaluate_metric.py

# Bezier dataset generation & OBJ <-> NPY grid conversion
python "bezier dataset.py"
python obj2npy.py`,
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
    copyCodeBtn.addEventListener("click", () => copyText(codeEl.textContent.trim(), copyCodeBtn, "Command snippet", codeEl));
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
