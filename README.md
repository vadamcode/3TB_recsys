Open http://127.0.0.1:8000/docs for the interactive API.

## Layout

```
src/recsys/
  data.py            loading, id mapping, leave-one-out split
  metrics.py         HR, NDCG, MRR, coverage, novelty, diversity, popularity bias
  evaluation.py      full-ranking evaluation over all movies
  registry.py        model factory, saving and loading
  train.py           training entry point
  evaluate.py        evaluation entry point
  models/
    base.py          recommender interface, masking, top-k
    heuristics.py    popularity, trending, top rated, genre popular, watched together
    classic.py       content-based, user-KNN, item-KNN, ALS, hybrid
    sequential.py    SASRec and HSTU
app/
  main.py            FastAPI endpoints
  schemas.py         Pydantic request and response models
  service.py         model loading and recommendation logic
tests/               pytest suite (synthetic data, no download needed)
scripts/
  download_data.py   fetch MovieLens-1M
  make_figures.py    charts used in the report
  attack_experiment.py  shilling-attack vulnerability study
  cold_start_experiment.py  accuracy from only the last few ratings
.github/workflows/tests.yml   CI
```

## API

| Method | Path | Purpose |
|---|---|---|
| GET | /health | service status |
| GET | /models | available models |
| GET | /metrics | offline evaluation results |
| GET | /movies/search?q= | find movies by title |
| GET | /movies/{movie_id} | movie details |
| GET | /movies/{movie_id}/similar?method= | similar movies (item_knn, content, cowatch, hstu, sasrec) |
| GET | /users/{user_id}/history | a user's ratings, newest first |
| GET | /users/{user_id}/recommendations?model=&k= | personalised top-k |
| POST | /recommendations/session | top-k for an anonymous session (cold start) |

