-- Every rule here is enforced by the server, so a bug in the Python code cannot break it.

CREATE TABLE IF NOT EXISTS lesions (
    lesion_id VARCHAR(20) PRIMARY KEY,
    label     ENUM('akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc') NOT NULL,
    source    VARCHAR(20) NOT NULL,
    dx_type   VARCHAR(20) NOT NULL,
    sex       ENUM('female', 'male') NULL,
    age       TINYINT UNSIGNED NULL,
    fold      TINYINT UNSIGNED NOT NULL,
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
