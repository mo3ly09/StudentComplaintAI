-- StudentComplaintAI: migration 1, local prototype schema.
-- The application must enable foreign keys on EVERY connection.
BEGIN IMMEDIATE;

CREATE TABLE Users (
    userId INTEGER PRIMARY KEY,
    loginName TEXT NOT NULL COLLATE NOCASE UNIQUE CHECK (length(trim(loginName)) BETWEEN 1 AND 100),
    passwordHash TEXT NOT NULL CHECK (length(passwordHash) > 0),
    role TEXT NOT NULL CHECK (role IN ('student','staff','admin')),
    active INTEGER NOT NULL DEFAULT 0 CHECK (active IN (0,1)),
    createdAt TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
) STRICT;
CREATE TABLE Categories (
    categoryId INTEGER PRIMARY KEY,
    name TEXT NOT NULL COLLATE NOCASE UNIQUE CHECK (length(trim(name)) > 0),
    active INTEGER NOT NULL DEFAULT 1 CHECK (active IN (0,1))
) STRICT;
CREATE TABLE Departments (
    departmentId INTEGER PRIMARY KEY,
    name TEXT NOT NULL COLLATE NOCASE UNIQUE CHECK (length(trim(name)) > 0),
    active INTEGER NOT NULL DEFAULT 1 CHECK (active IN (0,1)),
    modelSupported INTEGER NOT NULL DEFAULT 0 CHECK (modelSupported IN (0,1))
) STRICT;
CREATE TABLE Complaints (
    complaintId INTEGER PRIMARY KEY,
    reference TEXT NOT NULL UNIQUE CHECK (length(trim(reference)) BETWEEN 1 AND 64),
    studentId INTEGER NOT NULL REFERENCES Users(userId),
    description TEXT NOT NULL CHECK (length(trim(description)) BETWEEN 1 AND 4000),
    status TEXT NOT NULL DEFAULT 'Submitted' CHECK (status IN ('Submitted','Pending Review','Assigned','In Progress','Resolved','Closed')),
    confirmedCategoryId INTEGER REFERENCES Categories(categoryId),
    confirmedSeverity TEXT CHECK (confirmedSeverity IN ('Low','Medium','High','Urgent')),
    confirmedDepartmentId INTEGER REFERENCES Departments(departmentId),
    assignedStaffId INTEGER REFERENCES Users(userId),
    createdAt TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
    updatedAt TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
    CHECK (status IN ('Submitted','Pending Review') OR
        (confirmedCategoryId IS NOT NULL AND confirmedSeverity IS NOT NULL AND
         confirmedDepartmentId IS NOT NULL AND assignedStaffId IS NOT NULL))
) STRICT;
CREATE TABLE ModelVersions (
    modelVersionId INTEGER PRIMARY KEY,
    task TEXT NOT NULL CHECK (task IN ('Category','Severity','Routing')),
    name TEXT NOT NULL CHECK (length(trim(name)) > 0),
    artifactFingerprint TEXT NOT NULL CHECK (length(artifactFingerprint)=64 AND artifactFingerprint NOT GLOB '*[^0-9a-f]*'),
    configurationJson TEXT NOT NULL CHECK (json_valid(configurationJson) AND json_type(configurationJson)='object'),
    createdAt TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
    UNIQUE(task, name, artifactFingerprint, configurationJson)
) STRICT;
CREATE TABLE InferenceRuns (
    inferenceRunId INTEGER PRIMARY KEY,
    complaintId INTEGER NOT NULL REFERENCES Complaints(complaintId),
    modelVersionId INTEGER NOT NULL REFERENCES ModelVersions(modelVersionId),
    outcome TEXT NOT NULL CHECK (outcome IN ('Success','Failed','Unavailable')),
    threshold REAL CHECK (threshold BETWEEN 0 AND 1),
    maximumScore REAL CHECK (maximumScore BETWEEN 0 AND 1),
    reviewFlag INTEGER NOT NULL CHECK (reviewFlag IN (0,1)),
    truncated INTEGER CHECK (truncated IN (0,1)),
    latencyMs REAL CHECK (latencyMs >= 0),
    createdAt TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
    CHECK ((outcome='Success' AND maximumScore IS NOT NULL AND latencyMs IS NOT NULL)
        OR (outcome IN ('Failed','Unavailable') AND maximumScore IS NULL AND reviewFlag=1)),
    CHECK (threshold IS NULL OR maximumScore IS NULL OR maximumScore >= threshold OR reviewFlag=1)
) STRICT;
CREATE TABLE Suggestions (
    suggestionId INTEGER PRIMARY KEY,
    inferenceRunId INTEGER NOT NULL REFERENCES InferenceRuns(inferenceRunId),
    rank INTEGER NOT NULL CHECK (rank BETWEEN 1 AND 3),
    label TEXT NOT NULL CHECK (length(trim(label)) > 0),
    score REAL NOT NULL CHECK (score BETWEEN 0 AND 1),
    UNIQUE(inferenceRunId, rank), UNIQUE(inferenceRunId, label)
) STRICT;
CREATE TABLE ComplaintEvents (
    eventId INTEGER PRIMARY KEY,
    complaintId INTEGER NOT NULL REFERENCES Complaints(complaintId),
    actorId INTEGER REFERENCES Users(userId),
    eventType TEXT NOT NULL CHECK (eventType IN ('Submitted','StatusChanged','DecisionConfirmed','DecisionOverridden','InferenceRecorded','UpdateAdded','Reopened')),
    previousState TEXT CHECK (previousState IN ('Submitted','Pending Review','Assigned','In Progress','Resolved','Closed')),
    newState TEXT CHECK (newState IN ('Submitted','Pending Review','Assigned','In Progress','Resolved','Closed')),
    reason TEXT NOT NULL CHECK (length(trim(reason)) > 0),
    detailsJson TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(detailsJson) AND json_type(detailsJson)='object'),
    createdAt TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
    CHECK (eventType NOT IN ('DecisionConfirmed','DecisionOverridden','Reopened') OR actorId IS NOT NULL)
) STRICT;
CREATE TABLE ComplaintUpdates (
    updateId INTEGER PRIMARY KEY,
    complaintId INTEGER NOT NULL REFERENCES Complaints(complaintId),
    authorId INTEGER NOT NULL REFERENCES Users(userId),
    visibility TEXT NOT NULL CHECK (visibility IN ('Student','Staff')),
    message TEXT NOT NULL CHECK (length(trim(message)) BETWEEN 1 AND 4000),
    createdAt TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
) STRICT;

CREATE INDEX ComplaintsStudentIndex ON Complaints(studentId, createdAt);
CREATE INDEX ComplaintsQueueIndex ON Complaints(status, createdAt);
CREATE INDEX ComplaintsDepartmentIndex ON Complaints(confirmedDepartmentId, status);
CREATE INDEX ComplaintsCreatedIndex ON Complaints(createdAt);
CREATE INDEX InferenceComplaintIndex ON InferenceRuns(complaintId, createdAt);
CREATE INDEX EventsComplaintIndex ON ComplaintEvents(complaintId, eventId);
CREATE INDEX UpdatesComplaintIndex ON ComplaintUpdates(complaintId, visibility, createdAt);

-- Structural role checks are not a substitute for request authentication.
CREATE TRIGGER ComplaintInsertGuard BEFORE INSERT ON Complaints
BEGIN
    SELECT CASE WHEN NOT EXISTS (SELECT 1 FROM Users WHERE userId=NEW.studentId AND role='student')
        THEN RAISE(ABORT,'Complaint owner must be a student') END;
    SELECT CASE WHEN NEW.status <> 'Submitted' OR NEW.confirmedCategoryId IS NOT NULL OR
        NEW.confirmedSeverity IS NOT NULL OR NEW.confirmedDepartmentId IS NOT NULL OR NEW.assignedStaffId IS NOT NULL
        THEN RAISE(ABORT,'New complaint must be submitted without confirmed decisions') END;
END;
CREATE TRIGGER ComplaintUpdateGuard BEFORE UPDATE ON Complaints
BEGIN
    SELECT CASE WHEN NEW.studentId <> OLD.studentId OR NEW.reference <> OLD.reference OR NEW.description <> OLD.description
        THEN RAISE(ABORT,'Original submission is immutable') END;
    SELECT CASE WHEN NEW.assignedStaffId IS NOT NULL AND NOT EXISTS
        (SELECT 1 FROM Users WHERE userId=NEW.assignedStaffId AND role IN ('staff','admin'))
        THEN RAISE(ABORT,'Assigned user must be staff or admin') END;
    SELECT CASE WHEN NEW.status <> OLD.status AND NOT (
        (OLD.status='Submitted' AND NEW.status='Pending Review') OR
        (OLD.status='Pending Review' AND NEW.status='Assigned') OR
        (OLD.status='Assigned' AND NEW.status='In Progress') OR
        (OLD.status='In Progress' AND NEW.status='Resolved') OR
        (OLD.status='Resolved' AND NEW.status IN ('Closed','Pending Review')) OR
        (OLD.status='Closed' AND NEW.status='Pending Review'))
        THEN RAISE(ABORT,'Invalid complaint status transition') END;
END;
CREATE TRIGGER UserRoleGuard BEFORE UPDATE OF role ON Users
WHEN NEW.role <> OLD.role AND (EXISTS (SELECT 1 FROM Complaints WHERE studentId=OLD.userId OR assignedStaffId=OLD.userId)
    OR EXISTS (SELECT 1 FROM ComplaintEvents WHERE actorId=OLD.userId)
    OR EXISTS (SELECT 1 FROM ComplaintUpdates WHERE authorId=OLD.userId))
BEGIN SELECT RAISE(ABORT,'Referenced user role cannot be changed'); END;
CREATE TRIGGER SuggestionGuard BEFORE INSERT ON Suggestions
BEGIN
    SELECT CASE WHEN NOT EXISTS (SELECT 1 FROM InferenceRuns WHERE inferenceRunId=NEW.inferenceRunId AND outcome='Success')
        THEN RAISE(ABORT,'Only successful inference may have suggestions') END;
    SELECT CASE WHEN NEW.rank > 1 AND NOT EXISTS (SELECT 1 FROM InferenceRuns r JOIN ModelVersions m
        ON m.modelVersionId=r.modelVersionId WHERE r.inferenceRunId=NEW.inferenceRunId AND m.task='Routing')
        THEN RAISE(ABORT,'Only routing may have multiple suggestions') END;
    SELECT CASE WHEN NEW.rank=1 AND ABS(NEW.score-(SELECT maximumScore FROM InferenceRuns WHERE inferenceRunId=NEW.inferenceRunId)) > 0.000001
        THEN RAISE(ABORT,'First score must match maximum score') END;
    SELECT CASE WHEN NEW.rank>1 AND NOT EXISTS (SELECT 1 FROM Suggestions WHERE inferenceRunId=NEW.inferenceRunId
        AND rank=NEW.rank-1 AND score>=NEW.score) THEN RAISE(ABORT,'Suggestions must be inserted in ranked order') END;
END;
CREATE TRIGGER StaffEventGuard BEFORE INSERT ON ComplaintEvents
WHEN NEW.eventType IN ('DecisionConfirmed','DecisionOverridden','Reopened')
BEGIN SELECT CASE WHEN NOT EXISTS (SELECT 1 FROM Users WHERE userId=NEW.actorId AND role IN ('staff','admin'))
    THEN RAISE(ABORT,'Staff decision requires staff actor') END; END;
CREATE TRIGGER StaffUpdateGuard BEFORE INSERT ON ComplaintUpdates
BEGIN SELECT CASE WHEN NOT EXISTS (SELECT 1 FROM Users WHERE userId=NEW.authorId AND role IN ('staff','admin'))
    THEN RAISE(ABORT,'Complaint update requires staff author') END; END;

-- Preserve experimental suggestions and audit records; corrections are new rows.
CREATE TRIGGER EventsNoUpdate BEFORE UPDATE ON ComplaintEvents BEGIN SELECT RAISE(ABORT,'Audit events are append only'); END;
CREATE TRIGGER EventsNoDelete BEFORE DELETE ON ComplaintEvents BEGIN SELECT RAISE(ABORT,'Audit events are append only'); END;
CREATE TRIGGER SuggestionsNoUpdate BEFORE UPDATE ON Suggestions BEGIN SELECT RAISE(ABORT,'Suggestions are immutable'); END;
CREATE TRIGGER SuggestionsNoDelete BEFORE DELETE ON Suggestions BEGIN SELECT RAISE(ABORT,'Suggestions are immutable'); END;
CREATE TRIGGER InferenceNoUpdate BEFORE UPDATE ON InferenceRuns BEGIN SELECT RAISE(ABORT,'Inference runs are immutable'); END;
CREATE TRIGGER InferenceNoDelete BEFORE DELETE ON InferenceRuns BEGIN SELECT RAISE(ABORT,'Inference runs are immutable'); END;
CREATE TRIGGER ModelsNoUpdate BEFORE UPDATE ON ModelVersions BEGIN SELECT RAISE(ABORT,'Model versions are immutable'); END;
CREATE TRIGGER ModelsNoDelete BEFORE DELETE ON ModelVersions BEGIN SELECT RAISE(ABORT,'Model versions are immutable'); END;

-- These are research labels, not a verified university directory.
INSERT INTO Categories(name) VALUES ('Academic'),('Administrative'),('Finance'),('Infrastructure'),('Technical');
INSERT INTO Departments(name,modelSupported) VALUES ('Canteen',1),('Department Head',1),('Finance',1),('IT',1),('Library',1),
    ('Maintenance',1),('Proctorial',1),('Registrar',1),('Student Welfare',1),('Transport & Parking',1);
PRAGMA user_version=1;
COMMIT;
