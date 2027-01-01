from psycopg_pool import AsyncConnectionPool

SCHEMA = """
CREATE TABLE IF NOT EXISTS decisions (
    id uuid PRIMARY KEY,
    created_at timestamptz NOT NULL DEFAULT now(),
    text_hmac text NOT NULL,
    risk double precision,
    decision text NOT NULL,
    action text NOT NULL,
    reason text NOT NULL,
    model_version text NOT NULL,
    latency_ms double precision NOT NULL
);
CREATE TABLE IF NOT EXISTS review_queue (
    decision_id uuid PRIMARY KEY REFERENCES decisions(id),
    masked_text text NOT NULL,
    expires_at timestamptz NOT NULL
);
"""


class Store:
    def __init__(self, url, review_days):
        self.pool = AsyncConnectionPool(
            url, min_size=1, max_size=5, open=False, timeout=1, reconnect_timeout=5,
            check=AsyncConnectionPool.check_connection,
        )
        self.review_days = review_days

    async def open(self):
        await self.pool.open(wait=True, timeout=30)
        async with self.pool.connection() as connection:
            await connection.execute("SELECT pg_advisory_xact_lock(7301)")
            await connection.execute(SCHEMA)

    async def close(self):
        await self.pool.close()

    async def ping(self):
        async with self.pool.connection() as connection:
            await connection.execute("SELECT 1")

    async def save(self, record, masked_text):
        async with self.pool.connection() as connection:
            await connection.execute(
                "INSERT INTO decisions (id, text_hmac, risk, decision, action, reason, model_version, latency_ms) "
                "VALUES (%(id)s, %(text_hmac)s, %(risk)s, %(decision)s, %(action)s, %(reason)s, "
                "%(model_version)s, %(latency_ms)s)",
                record,
            )
            if record["decision"] == "review" and masked_text is not None:
                await connection.execute(
                    "INSERT INTO review_queue VALUES (%s, %s, now() + make_interval(days => %s))",
                    (record["id"], masked_text, self.review_days),
                )

    async def purge(self):
        async with self.pool.connection() as connection:
            await connection.execute("DELETE FROM review_queue WHERE expires_at < now()")
