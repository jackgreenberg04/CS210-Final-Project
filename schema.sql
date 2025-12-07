
CREATE TABLE IF NOT EXISTS raw_emails (
    id              SERIAL PRIMARY KEY,
    dataset_source  TEXT NOT NULL,           
    label_raw       TEXT NOT NULL,           
    subject         TEXT,                    
    body            TEXT NOT NULL,
    received_at     TIMESTAMP,               -- optional
    metadata        JSONB                    -- optional 
);

CREATE TABLE IF NOT EXISTS processed_emails (
    email_id            INTEGER PRIMARY KEY REFERENCES raw_emails(id) ON DELETE CASCADE,
    label               BOOLEAN NOT NULL,    -- TRUE = spam, FALSE = ham
    subject_clean       TEXT,
    body_clean          TEXT,
    num_chars           INTEGER,
    num_words           INTEGER,
    num_links           INTEGER,
    has_reply_prefix    BOOLEAN,
    has_forward_prefix  BOOLEAN
);

CREATE TABLE IF NOT EXISTS model_runs (
    id          SERIAL PRIMARY KEY,
    model_name  TEXT NOT NULL,              
    created_at  TIMESTAMP NOT NULL DEFAULT NOW(),
    params      JSONB,                      
    notes       TEXT
);

CREATE TABLE IF NOT EXISTS predictions (
    model_run_id    INTEGER REFERENCES model_runs(id) ON DELETE CASCADE,
    email_id        INTEGER REFERENCES raw_emails(id) ON DELETE CASCADE,
    y_true          BOOLEAN,
    y_pred          BOOLEAN,
    proba_spam      DOUBLE PRECISION,
    PRIMARY KEY (model_run_id, email_id)
);
