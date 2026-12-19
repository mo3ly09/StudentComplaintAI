"""Optional human-confirmed detail taxonomy, independent of AI labels."""
VERSION = "EightCategoryV1"
SOURCE = "StaffConfirmed"
DEFINITIONS = {
    "Academic": "Teaching, curriculum, course delivery, learning support or teaching-related instructor conduct (not exams or marking).",
    "Assessment": "Exam arrangements, coursework marking, grades, assessment feedback, appeals or assessment deadlines.",
    "Registration": "Admission, enrolment, module registration, add/drop or official registration records; technical faults belong to IT.",
    "Fees": "Tuition, institutional charges, fee statements, refunds, payments or fee-related financial arrangements.",
    "Facilities": "Physical premises, installed facilities, cleanliness, accessibility, maintenance or physical environment.",
    "IT": "Computer, network, software, digital access or electronic equipment faults, regardless of location.",
    "Library": "Library lending, collections, resource access, policies or booking processes; exclude primarily technical or physical faults.",
    "Student Services": "Student-facing administration or support not covered above, including welfare, transport, catering and non-fee support.",
}
CATEGORIES = tuple(DEFINITIONS)


def validate(label):
    """Blank means no human-confirmed label; never infer or map a label."""
    if label is None or label == "":
        return None
    if not isinstance(label, str) or label not in CATEGORIES:
        raise ValueError("Select one of the eight detailed categories or leave unconfirmed")
    return label


def eventData(label):
    return {"taxonomy": VERSION, "source": SOURCE, "label": label} if label is not None else None


def readEvent(data):
    detail = data.get("detailedCategory") if isinstance(data, dict) else None
    if (isinstance(detail, dict) and detail.get("taxonomy") == VERSION
            and detail.get("source") == SOURCE and detail.get("label") in CATEGORIES):
        return detail["label"]
    return None


# Slots refer to the alias c in the caller's Complaints query. On reopen the
# latest relevant event invalidates the previous selection, even before a
# fresh assignment. Old assignments without an explicit label stay blank.
CURRENT_EVENT_SQL = """
CASE WHEN c.status NOT IN ('Submitted','Pending Review') THEN (
    SELECT CASE WHEN e.eventType IN ('DecisionConfirmed','DecisionOverridden')
      AND e.previousState='Pending Review' AND e.newState='Assigned'
      AND json_extract(e.detailsJson,'$.detailedCategory.taxonomy')='EightCategoryV1'
      AND json_extract(e.detailsJson,'$.detailedCategory.source')='StaffConfirmed'
      THEN json_extract(e.detailsJson,'$.detailedCategory.label') END
    FROM ComplaintEvents e
    WHERE e.complaintId=c.complaintId
      AND e.eventType IN ('DecisionConfirmed','DecisionOverridden','Reopened')
    ORDER BY e.eventId DESC LIMIT 1
) END
"""
