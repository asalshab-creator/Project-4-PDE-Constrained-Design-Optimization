# Project 4: footbridge design optimization

Minimum-mass design of a 15 m Pratt-truss steel footbridge. We use our own 3D frame
FE code, adjoint gradients and SLSQP. The report is `index.md`, which GitHub Pages serves
together with the 3D viewer in `assets/viewer.js`.

```
pip install -r requirements.txt
python run_all.py          # verification, gradient check, optimization, site export
```

To preview the site locally: `bundle exec jekyll serve`, or push the repo and turn on Pages
(Settings → Pages → Deploy from a branch → `main`, `/ (root)`).

| Path | Contents |
|---|---|
| `src/` | element (JAX), sparse assembly/solvers, bridge model + adjoints |
| `verify.py`, `gradcheck.py`, `optimize.py`, `export_site.py` | the pipeline |
| `results/` | raw outputs of each step (JSON) |
| `assets/results.json`, `_data/`, `_includes/`, `assets/fig/` | everything the site reads |
