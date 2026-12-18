-- Migration 2: durable account-management events. Executed inside a transaction.
CREATE TABLE AccountEvents (
    accountEventId INTEGER PRIMARY KEY,
    actorId INTEGER REFERENCES Users(userId),
    actorLoginName TEXT,
    targetId INTEGER NOT NULL REFERENCES Users(userId),
    targetLoginName TEXT NOT NULL CHECK(length(targetLoginName) BETWEEN 1 AND 100),
    targetRole TEXT NOT NULL CHECK(targetRole IN ('student','staff','admin')),
    source TEXT NOT NULL CHECK(source IN ('WebAdministrator','LocalProvisioning')),
    eventType TEXT NOT NULL CHECK(eventType IN ('Created','Enabled','Disabled','PasswordReset','DisabledCredentialRotated')),
    oldActive INTEGER CHECK(oldActive IN (0,1)),
    newActive INTEGER NOT NULL CHECK(newActive IN (0,1)),
    createdAt TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
    CHECK ((source='WebAdministrator' AND actorId IS NOT NULL AND actorLoginName IS NOT NULL)
        OR (source='LocalProvisioning' AND actorId IS NULL AND actorLoginName IS NULL AND eventType<>'Created')),
    CHECK ((eventType='Created' AND oldActive IS NULL AND newActive=1)
        OR (eventType='Enabled' AND oldActive IS NOT NULL AND oldActive=0 AND newActive=1)
        OR (eventType='Disabled' AND oldActive IS NOT NULL AND oldActive=1 AND newActive=0)
        OR (eventType='PasswordReset' AND oldActive IS NOT NULL AND oldActive=1 AND newActive=1)
        OR (eventType='DisabledCredentialRotated' AND source='LocalProvisioning' AND oldActive IS NOT NULL AND oldActive=0 AND newActive=0))
) STRICT;
CREATE INDEX AccountEventsTarget ON AccountEvents(targetId,accountEventId DESC);
CREATE INDEX AccountEventsType ON AccountEvents(eventType,accountEventId DESC);

CREATE TRIGGER AccountEventsGuard BEFORE INSERT ON AccountEvents
BEGIN
    SELECT CASE WHEN EXISTS (SELECT 1 FROM AccountEvents WHERE accountEventId=NEW.accountEventId)
        THEN RAISE(ABORT,'Account events cannot be replaced') END;
    SELECT CASE WHEN NOT EXISTS (SELECT 1 FROM Users WHERE userId=NEW.targetId
        AND loginName=NEW.targetLoginName COLLATE BINARY AND role=NEW.targetRole AND active=NEW.newActive)
        THEN RAISE(ABORT,'Account event target mismatch') END;
    SELECT CASE WHEN NEW.source='WebAdministrator' AND NOT EXISTS
        (SELECT 1 FROM Users WHERE userId=NEW.actorId AND loginName=NEW.actorLoginName COLLATE BINARY
            AND role='admin' AND active=1)
        THEN RAISE(ABORT,'Account event requires active administrator') END;
END;
CREATE TRIGGER AccountEventsNoUpdate BEFORE UPDATE ON AccountEvents
BEGIN SELECT RAISE(ABORT,'Account events are append only'); END;
CREATE TRIGGER AccountEventsNoDelete BEFORE DELETE ON AccountEvents
BEGIN SELECT RAISE(ABORT,'Account events are append only'); END;
PRAGMA user_version=2;
