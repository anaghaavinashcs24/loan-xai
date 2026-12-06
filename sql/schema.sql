-- LoanLens schema (SQLite). Generated from app/models.py; the ORM remains the source of truth.

CREATE TABLE user (
	id INTEGER NOT NULL, 
	name VARCHAR(120) NOT NULL, 
	email VARCHAR(200) NOT NULL, 
	phone VARCHAR(20), 
	password_hash VARCHAR(256) NOT NULL, 
	role VARCHAR(20) NOT NULL, 
	employee_id VARCHAR(40), 
	large_text BOOLEAN, 
	created_at DATETIME, 
	PRIMARY KEY (id)
);

CREATE UNIQUE INDEX ix_user_email ON user (email);

CREATE TABLE application (
	id INTEGER NOT NULL, 
	user_id INTEGER NOT NULL, 
	created_at DATETIME, 
	loan_category VARCHAR(20) NOT NULL, 
	purpose VARCHAR(300), 
	inputs JSON NOT NULL, 
	derived JSON NOT NULL, 
	statement JSON, 
	model_key VARCHAR(20) NOT NULL, 
	model_version VARCHAR(40), 
	probability FLOAT, 
	model_decision VARCHAR(40), 
	recommendation VARCHAR(40), 
	recommendation_reasons JSON, 
	explanation JSON, 
	narrative JSON, 
	affordability JSON, 
	status VARCHAR(20), 
	submitted_at DATETIME, 
	applicant_note TEXT, 
	officer_id INTEGER, 
	officer_decision VARCHAR(20), 
	officer_reason TEXT, 
	decided_at DATETIME, 
	is_override BOOLEAN, 
	PRIMARY KEY (id), 
	FOREIGN KEY(user_id) REFERENCES user (id), 
	FOREIGN KEY(officer_id) REFERENCES user (id)
);

CREATE INDEX ix_application_status ON application (status);
CREATE INDEX ix_application_user_id ON application (user_id);

CREATE TABLE audit_event (
	id INTEGER NOT NULL, 
	application_id INTEGER NOT NULL, 
	actor_id INTEGER, 
	action VARCHAR(40) NOT NULL, 
	note TEXT, 
	created_at DATETIME, 
	PRIMARY KEY (id), 
	FOREIGN KEY(application_id) REFERENCES application (id), 
	FOREIGN KEY(actor_id) REFERENCES user (id)
);

CREATE INDEX ix_audit_event_application_id ON audit_event (application_id);
