#!/usr/bin/env bash
set -euo pipefail

import_config() {
  docker compose exec -T n8n sh -ec '
    temp_dir=$(mktemp -d)
    input="$temp_dir/import.json"
    cleanup() {
      rm -f "$input"
      rmdir "$temp_dir"
    }
    trap cleanup EXIT
    cat > "$input"
    n8n "$1" --input="$input"
  ' sh "$1"
}

import_config import:credentials <<'JSON'
[
  {
    "id": "m2tKafkaCred0001",
    "name": "Math2Tex Kafka",
    "type": "kafka",
    "data": {
      "clientId": "math2tex-n8n",
      "brokers": "kafka:9092",
      "ssl": false,
      "authentication": false
    }
  }
]
JSON

import_config import:workflow <<'JSON'
[
  {
    "id": "m2tKafkaTrig0001",
    "name": "Math2Tex - Kafka Trigger",
    "active": false,
    "settings": {"executionOrder": "v1"},
    "nodes": [
      {
        "id": "b7f6820b-77fa-4736-a8b5-10fde43c4703",
        "name": "Kafka Trigger",
        "type": "n8n-nodes-base.kafkaTrigger",
        "typeVersion": 2,
        "position": [0, 0],
        "parameters": {
          "topic": "math2tex.requests",
          "groupId": "math2tex-n8n",
          "resolveOffset": "onSuccess",
          "options": {"jsonParseMessage": true, "fromBeginning": true}
        },
        "credentials": {
          "kafka": {"id": "m2tKafkaCred0001", "name": "Math2Tex Kafka"}
        }
      },
      {
        "id": "a608ab1d-5db9-4d57-8fc1-09748f934fa7",
        "name": "Math2Tex API",
        "type": "n8n-nodes-base.httpRequest",
        "typeVersion": 4.5,
        "position": [260, 0],
        "parameters": {
          "method": "POST",
          "url": "http://api:8000/internal/translate",
          "sendBody": true,
          "contentType": "json",
          "specifyBody": "json",
          "jsonBody": "={{ $json.message }}"
        }
      }
    ],
    "connections": {
      "Kafka Trigger": {
        "main": [[{"node": "Math2Tex API", "type": "main", "index": 0}]]
      }
    }
  }
]
JSON
