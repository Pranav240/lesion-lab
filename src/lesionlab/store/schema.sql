-- Every rule here is enforced by the server, so a bug in the Python code cannot break it.

CREATE TABLE IF NOT EXISTS lesions (
    lesion_id VARCHAR(20) PRIMARY KEY,
    label     ENUM('akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc') NOT NULL,
    source    VARCHAR(20) NOT NULL,
    dx_type   VARCHAR(20) NOT NULL,
    sex       ENUM('female', 'male') NULL,
    age       TINYINT UNSIGNED NULL,
    fold      TINYINT UNSIGNED NOT NULL,
    UNIQUE (lesion_id, fold), -- lets training_lesions point at a lesion together with its fold
    CONSTRAINT fold_in_range CHECK (fold < 5)
);

-- An image belongs to one lesion and a lesion to one fold, so photos of one lesion can never end up
-- on both sides of a split.
CREATE TABLE IF NOT EXISTS images (
    image_id      VARCHAR(20) PRIMARY KEY,
    lesion_id     VARCHAR(20) NOT NULL,
    ham_lesion_id VARCHAR(20) NOT NULL,
    FOREIGN KEY (lesion_id) REFERENCES lesions (lesion_id)
);

CREATE TABLE IF NOT EXISTS models (
    model_id   INT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
    arm        VARCHAR(40) NOT NULL,
    code       VARCHAR(60) NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (arm, code)
);

-- The melanoma cutoff learned on each fold's inner validation lesions.
CREATE TABLE IF NOT EXISTS model_folds (
    model_id INT UNSIGNED NOT NULL,
    fold     TINYINT UNSIGNED NOT NULL,
    cutoff   DOUBLE NOT NULL,
    PRIMARY KEY (model_id, fold),
    FOREIGN KEY (model_id) REFERENCES models (model_id),
    CONSTRAINT cutoff_is_probability CHECK (cutoff BETWEEN 0 AND 1)
);

-- One prediction per model and lesion, made by the fold model that never saw the lesion.
CREATE TABLE IF NOT EXISTS predictions (
    model_id   INT UNSIGNED NOT NULL,
    lesion_id  VARCHAR(20) NOT NULL,
    p_melanoma DOUBLE NOT NULL,
    PRIMARY KEY (model_id, lesion_id),
    FOREIGN KEY (model_id) REFERENCES models (model_id),
    FOREIGN KEY (lesion_id) REFERENCES lesions (lesion_id),
    CONSTRAINT risk_is_probability CHECK (p_melanoma BETWEEN 0 AND 1)
);

CREATE TABLE IF NOT EXISTS audit_log (
    entry_id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
    at       TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
    actor    VARCHAR(80) NOT NULL,
    action   VARCHAR(40) NOT NULL,
    subject  VARCHAR(80) NOT NULL,
    details  JSON NOT NULL
);

DROP TRIGGER IF EXISTS audit_log_no_update;

CREATE TRIGGER audit_log_no_update BEFORE UPDATE ON audit_log FOR EACH ROW
    SIGNAL SQLSTATE '45000' SET MESSAGE_TEXT = 'the audit log cannot be changed';

DROP TRIGGER IF EXISTS audit_log_no_delete;

CREATE TRIGGER audit_log_no_delete BEFORE DELETE ON audit_log FOR EACH ROW
    SIGNAL SQLSTATE '45000' SET MESSAGE_TEXT = 'the audit log cannot be deleted from';

-- Melanomas found and other lesions cleared, worked out from the stored risks and cutoffs.
CREATE OR REPLACE VIEW melanoma_results AS
SELECT
    m.arm,
    m.code,
    l.source,
    l.label = 'mel'         AS is_melanoma,
    p.p_melanoma > f.cutoff AS flagged,
    COUNT(*)                AS lesions
FROM predictions p
JOIN models m      ON m.model_id = p.model_id
JOIN lesions l     ON l.lesion_id = p.lesion_id
JOIN model_folds f ON f.model_id = p.model_id AND f.fold = l.fold
GROUP BY m.arm, m.code, l.source, is_melanoma, flagged;

-- The tables below belong to the retraining simulation, docs/RETRAIN_PLAN.md.

CREATE TABLE IF NOT EXISTS batches (
    batch_id    VARCHAR(40) PRIMARY KEY,
    position    TINYINT UNSIGNED NOT NULL UNIQUE,
    received_at TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3)
);

-- What was delivered, right or wrong. The label is the one in the delivery.
CREATE TABLE IF NOT EXISTS batch_lesions (
    batch_id  VARCHAR(40) NOT NULL,
    line      SMALLINT UNSIGNED NOT NULL,
    lesion_id VARCHAR(20) NOT NULL,
    label     VARCHAR(20) NOT NULL,
    PRIMARY KEY (batch_id, line),
    FOREIGN KEY (batch_id) REFERENCES batches (batch_id)
);

-- One decision per batch, so a step that runs twice cannot decide twice.
CREATE TABLE IF NOT EXISTS batch_decisions (
    batch_id       VARCHAR(40) PRIMARY KEY,
    decision       ENUM('first', 'refused', 'promoted', 'kept', 'set_aside') NOT NULL,
    reason         VARCHAR(300) NOT NULL,
    champion_after INT UNSIGNED NULL,
    details        JSON NOT NULL,
    decided_at     TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
    FOREIGN KEY (batch_id) REFERENCES batches (batch_id)
);

-- Lesions that new models may train on. The server itself guarantees that a lesion gets in only once,
-- and that no gate (fold 3) or final-check (fold 4) lesion ever gets in.
CREATE TABLE IF NOT EXISTS training_lesions (
    lesion_id VARCHAR(20) PRIMARY KEY,
    fold      TINYINT UNSIGNED NOT NULL,
    label     ENUM('akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc') NOT NULL,
    batch_id  VARCHAR(40) NOT NULL,
    FOREIGN KEY (lesion_id, fold) REFERENCES lesions (lesion_id, fold),
    FOREIGN KEY (batch_id) REFERENCES batches (batch_id),
    CONSTRAINT never_gate_or_final CHECK (fold < 3)
);

-- What users of the assistant asked it to remember, docs/ASSISTANT_PLAN.md. This is the only table the
-- app account may delete from, and it may change the text but never the owner of a memory.
CREATE TABLE IF NOT EXISTS memories (
    memory_id  BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
    user_id    VARCHAR(40) NOT NULL,
    text       VARCHAR(300) NOT NULL,
    created_at TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
    INDEX (user_id)
);
