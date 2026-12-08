# Reproducibility packages for the top 6 teams (host Oscar Pellicer, pasted by owner 2026-12-08)

- Top 6 teams at the deadline must submit a reproducibility package to be eligible for final ranking and prizes.
- GitHub repository under MIT or Apache-2.0 containing:
  - code to train the model from the ClimX data and to run inference from the test forcings to the submission file;
    inference code must also be able to save the daily fields;
  - weights or fitted parameters, in the repo or as a download link (Hugging Face, Zenodo);
  - README: environment setup, exact training and inference commands, hardware, approximate runtimes. Inference must
    run within 24 h on one accelerator with at most 80 GB accelerator memory and at most 256 GB RAM;
  - short model description: method, how main parameters and hyperparameters were chosen;
  - the selected final Kaggle submission that determines the ranking (name or ID, score).
- Fix random seeds.
- Repo stays private during verification: share with GitHub user OscarPellicer, send link to oscar.pellicer@uv.es,
  ideally by 2026-12-15; grace to 2026-12-22, then disqualification. Prize-eligible teams make repos public before
  final results. A disqualified team is replaced by the next on the leaderboard.
