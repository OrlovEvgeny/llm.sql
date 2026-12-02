# llm.sql

LLM inference in ClickHouse. [`llm.sql`](llm.sql) contains the inference code and loads Qwen3-0.6B from Hugging Face.

## Setup

```sh
make up && make load
```

`MODEL` defaults to `qwen3`. `MAX_TOKENS` defaults to 16. `make down` stops ClickHouse and keeps the model in the Docker volume.

## SQL

```sh
docker compose exec clickhouse clickhouse-client --database=qwen3
```

```sql
SELECT * FROM llm_chat(
    model = 'qwen3',
    prompt = 'What is the capital of the Netherlands? Answer in one sentence.',
    max_tokens = 16
) FORMAT Vertical;
```

Use `llm_generate` with the same arguments for plain text completion.
