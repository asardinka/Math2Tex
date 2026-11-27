#!/usr/bin/env bash
set -euo pipefail

docker compose exec -T n8n sh -ec '
  temp_dir=$(mktemp -d)
  input="$temp_dir/workflow.json"
  cleanup() {
    rm -f "$input"
    rmdir "$temp_dir"
  }
  trap cleanup EXIT
  cat > "$input"
  n8n import:workflow --input="$input"
' <<'JSON'
[
  {
    "id": "m2tDriftCheck001",
    "name": "Math2Tex - Data Drift",
    "active": false,
    "settings": {"executionOrder": "v1", "timezone": "Europe/Moscow"},
    "nodes": [
      {
        "id": "7d9b676b-5fd2-4f6a-bf63-14f7e5fe8ef8",
        "name": "Schedule Trigger",
        "type": "n8n-nodes-base.scheduleTrigger",
        "typeVersion": 1.4,
        "position": [0, 0],
        "parameters": {
          "rule": {"interval": [{"field": "minutes", "minutesInterval": 5}]}
        }
      },
      {
        "id": "42bfc40b-b037-49ed-826b-bfc180144a20",
        "name": "Evidently Report",
        "type": "n8n-nodes-base.httpRequest",
        "typeVersion": 4.5,
        "position": [260, 0],
        "parameters": {
          "method": "POST",
          "url": "http://api:8000/internal/drift/run",
          "options": {"timeout": 90000}
        }
      }
    ],
    "connections": {
      "Schedule Trigger": {
        "main": [[{"node": "Evidently Report", "type": "main", "index": 0}]]
      }
    }
  }
]
JSON
