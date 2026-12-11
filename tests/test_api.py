def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["models_loaded"] >= 10


def test_models_lists_hstu(client):
    names = {m["name"] for m in client.get("/models").json()}
    assert {"hstu", "sasrec", "hybrid", "item_knn", "popular"} <= names


def test_movie_lookup(client):
    r = client.get("/movies/1")
    assert r.status_code == 200
    assert r.json()["movie_id"] == 1
    assert client.get("/movies/999999").status_code == 404


def test_movie_search(client):
    r = client.get("/movies/search", params={"q": "story"})
    assert r.status_code == 200
    assert len(r.json()) > 0
    assert client.get("/movies/search", params={"q": "s"}).status_code == 422


def test_user_recommendations_default_model(client):
    r = client.get("/users/1/recommendations", params={"k": 5})
    assert r.status_code == 200
    body = r.json()
    assert body["model"] == "hstu"
    assert len(body["items"]) == 5
    assert [i["rank"] for i in body["items"]] == [1, 2, 3, 4, 5]


def test_recommendations_exclude_history(client):
    seen = {i["movie_id"] for i in client.get("/users/2/history", params={"limit": 500}).json()["items"]}
    for model in ["hstu", "hybrid", "item_knn", "popular"]:
        recs = client.get("/users/2/recommendations", params={"model": model, "k": 10}).json()["items"]
        assert not seen & {i["movie_id"] for i in recs}


def test_every_model_answers(client):
    for m in client.get("/models").json():
        r = client.get("/users/3/recommendations", params={"model": m["name"], "k": 3})
        assert r.status_code == 200, m["name"]


def test_recommendation_errors(client):
    assert client.get("/users/999999/recommendations").status_code == 404
    assert client.get("/users/1/recommendations", params={"model": "nope"}).status_code == 400
    assert client.get("/users/1/recommendations", params={"k": 0}).status_code == 422
    assert client.get("/users/1/recommendations", params={"k": 1000}).status_code == 422


def test_session_recommendations_for_new_user(client):
    r = client.post("/recommendations/session", json={"movie_ids": [1, 2, 3], "model": "hstu", "k": 5})
    assert r.status_code == 200
    ids = {i["movie_id"] for i in r.json()["items"]}
    assert len(ids) == 5
    assert not ids & {1, 2, 3}


def test_session_validation(client):
    assert client.post("/recommendations/session", json={"movie_ids": []}).status_code == 422
    assert client.post("/recommendations/session", json={"movie_ids": [999999]}).status_code == 404
    assert client.post("/recommendations/session", json={"movie_ids": [1, 2], "ratings": [5]}).status_code == 422
    assert client.post("/recommendations/session", json={"movie_ids": [1], "model": "nope"}).status_code == 400


def test_similar_movies(client):
    for method in ["item_knn", "content", "hstu"]:
        r = client.get("/movies/1/similar", params={"method": method, "k": 5})
        assert r.status_code == 200
        assert 1 not in {i["movie_id"] for i in r.json()["items"]}
    assert client.get("/movies/1/similar", params={"method": "nope"}).status_code == 400


def test_user_history(client):
    r = client.get("/users/1/history", params={"limit": 3})
    assert r.status_code == 200
    body = r.json()
    assert body["total"] >= len(body["items"]) == 3
    times = [i["timestamp"] for i in body["items"]]
    assert times == sorted(times, reverse=True)


def test_offline_metrics(client):
    r = client.get("/metrics")
    assert r.status_code == 200
    assert {"HR@10", "NDCG@10"} <= set(r.json()[0])
