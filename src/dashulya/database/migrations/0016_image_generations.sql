CREATE TABLE IF NOT EXISTS image_generations (
    id BIGSERIAL PRIMARY KEY,
    chat_id BIGINT NOT NULL,
    user_id BIGINT NOT NULL CHECK (user_id > 0),
    created_at TIMESTAMPTZ NOT NULL,
    status TEXT NOT NULL DEFAULT 'reserved'
        CHECK (status IN ('reserved', 'generated', 'failed')),
    output_tokens INTEGER CHECK (output_tokens >= 0)
);

CREATE INDEX IF NOT EXISTS image_generations_user_created
    ON image_generations (user_id, created_at);
CREATE INDEX IF NOT EXISTS image_generations_chat_created
    ON image_generations (chat_id, created_at);

GRANT SELECT, INSERT, UPDATE, DELETE ON image_generations TO dashulya_app;
GRANT USAGE, SELECT ON SEQUENCE image_generations_id_seq TO dashulya_app;
