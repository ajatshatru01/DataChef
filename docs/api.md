# DataChef HTTP API v1

Start the local backend with `uvicorn api.main:app --host 127.0.0.1 --port 8000`.
Use one worker. Explore the [interactive API](http://127.0.0.1:8000/docs)
or download [OpenAPI JSON](http://127.0.0.1:8000/openapi.json) to generate client types.
These describe the public `/api/v1` contract. The React app and benchmark adapter
continue to use the existing unversioned endpoints.

## Run an investigation

Configure a provider in the environment before starting DataChef. Use a persistent
HTTP client so the server can recognize the workspace across requests.

```python
import requests

base = "http://127.0.0.1:8000/api/v1"
with requests.Session() as client:
    with open("orders.csv", "rb") as source:
        upload = client.post(f"{base}/datasets", files={"file": source})
    upload.raise_for_status()
    dataset = upload.json()
    session = f"{base}/sessions/{dataset['session_id']}"
    response = client.post(
        f"{session}/investigations", json={"question": "Summarize sales by region"}
    )
    response.raise_for_status()
    job = f"{base}/jobs/{response.json()['job_id']}"
    with client.get(f"{job}/events", stream=True) as events:
        events.raise_for_status()
        for line in events.iter_lines(decode_unicode=True):
            print(line)
    print(client.get(job).json())
    print(client.get(f"{session}/findings").json())
```

## Workspaces and sessions

- Preserve the `datachef` cookie or send a stable UUID in `X-DataChef-Browser`.
  An optional `X-DataChef-Tab` UUID separates live workspaces within a browser.
  Saved findings are shared across that browser's tabs. Legacy local archives
  are also readable. These IDs provide no authentication. Keep the server local.
- Each workspace has one active dataset. Uploading CSV or Parquet opens its
  first session. Use `POST /api/v1/sessions` with `{"dataset_id":"<uuid>"}`
  to start over on the same data. A replacement upload invalidates the old
  dataset ID. Only sessions with saved findings remain available as archives.
- Binary values in Parquet files must be valid UTF-8 for JSON previews.
  Invalid binary data returns HTTP 400 and leaves the workspace unchanged.
- Set `DATACHEF_MAX_UPLOAD_BYTES` to change the default 200 MiB file limit.
  The server checks the multipart spool before parsing. This is a file-size
  limit after receipt. Allow temporary disk space for the request and memory
  for the parsed table and profile.
- Use `GET /api/v1/sessions/{session_id}/export?format=md` for Markdown.
  Other options are `json` (default) and `ndjson`.

## Jobs and reconnects

- Start automatic discovery with `POST /api/v1/sessions/{session_id}/discoveries`
  and `{}`. Optionally send `max_candidates` or a list of zero-based `indices`.
  Both discovery and investigation return HTTP 202 with a job ID.
- Read `GET /api/v1/jobs/{job_id}` for status. A running job ends as
  `completed`, `failed` or `cancelled`. One job can run per workspace.
  Starting another job or replacing the session or dataset returns 409
  while a v1 job runs. Use `DELETE /api/v1/jobs/{job_id}` to cancel it.
  A provider call already in flight can finish. Late results are discarded.
- The events endpoint uses server-sent events with increasing IDs starting at 1.
  Events carry JSON data. Expect `step`, `candidate_start` (discovery),
  `finding`, optional `error` with a code and message, then `done` with an
  `ok` flag. Close the subscriber on `done`. Reconnect with `Last-Event-ID`
  or `?after=3` to resume after the last processed ID. Without a cursor the
  stream replays from the start. The legacy React stream still stops on disconnect.
- The latest eight v1 jobs per workspace are retained in memory. Idle workspaces
  expire after four hours. Restarting the process loses jobs and active datasets.
  Completed findings remain in the local archive.
- HTTP errors contain `code` and `detail`. Check terminal job status for failures
  after a request has been accepted. Completed findings from a partially failed
  discovery remain available.
