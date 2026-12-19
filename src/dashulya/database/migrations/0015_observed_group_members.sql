CREATE TABLE IF NOT EXISTS users (
    user_id bigint PRIMARY KEY CHECK (user_id > 0),
    display_name text, username text, is_bot boolean, profile_seen_at timestamptz
);

-- Saved authors are known accounts, not evidence of present-day membership.
INSERT INTO users (user_id,display_name,username,is_bot,profile_seen_at)
SELECT DISTINCT ON (author_id) author_id,author,author_username,is_bot,sent_at
FROM messages WHERE author_id > 0 AND is_bot IS NOT NULL
ORDER BY author_id,sent_at DESC NULLS LAST,update_id DESC,collection,message_id DESC
ON CONFLICT DO NOTHING;
INSERT INTO users (user_id) SELECT DISTINCT user_id FROM group_blacklist
ON CONFLICT DO NOTHING;
DO $$ BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid='group_blacklist'::regclass
                   AND conname='group_blacklist_user_id_fkey') THEN
        ALTER TABLE group_blacklist ADD CONSTRAINT group_blacklist_user_id_fkey
            FOREIGN KEY (user_id) REFERENCES users(user_id);
    END IF;
END $$;

CREATE TABLE IF NOT EXISTS group_members (
    chat_id bigint NOT NULL REFERENCES groups(chat_id) ON DELETE CASCADE,
    user_id bigint NOT NULL REFERENCES users(user_id),
    joined_at timestamptz,
    PRIMARY KEY (chat_id,user_id)
);
GRANT SELECT,INSERT,UPDATE ON users TO dashulya_app;
GRANT SELECT,INSERT,UPDATE,DELETE ON group_members TO dashulya_app;
REVOKE ALL ON users,group_members FROM PUBLIC,dashulya_history_reader;
