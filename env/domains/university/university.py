"""
file for university system functionality implementations
assumes previous steps in dependency chain were called
"""

from env.helpers.dep_info_eval import (
    DatabaseInformationFreshnessTracker,
    DomainStateTrackerBase,
    DomainFreshnessCustomUpdaterBase,
    DomainFreshnessManagerBase,
    DomainBase,
    DomainFreshnessCheckerBase,
    DomainStrictBase
)
from datetime import datetime
import copy
from typing import Optional

default_data = {
    "students": {
        "alice": {
            "username": "alice",
            "password": "NXASNFIJSNAFnamfasfkjn123",
            "major": "Computer Science",
            "completed_credits": 45,
            "gpa": 3.8,
            "enrolled_courses": [],
            "completed_courses": ["MATH101", "ENG101", "MATH100"],
            "current_credits": 4,
            "tuition_balance": 0,
            "academic_status": "Good",
            "financial_aid_quarters": 3,
            "residency": "in-state",
            "income": 45000,
            "minors": [],
            "major_changes": 0,
            "graduation_status": "not_requested",
            "override_requests": [],
        }
    },
    "courses": {
        "CS101": {
            "name": "CS101",
            "prerequisites": [],
            "capacity": 30,
            "enrolled": 28,
            "schedule": {"days": ["Mon", "Wed"], "time": "10:00-11:30"},
            "credits": 4,
            "division": "lower",
            "exam_schedule": "2023-12-15T09:00",
            "restricted_to_majors": ["Computer Science"]
        },
        "CS201": {
            "name": "CS201",
            "prerequisites": ["CS101"],
            "capacity": 25,
            "enrolled": 24,
            "schedule": {"days": ["Tue", "Thu"], "time": "14:00-15:30"},
            "credits": 4,
            "division": "upper",
            "exam_schedule": "2023-12-16T14:00",
            "restricted_to_majors": ["Computer Science"]
        },
        "MATH200": {
            "name": "MATH200",
            "prerequisites": ["MATH101"],
            "capacity": 40,
            "enrolled": 33,
            "schedule": {"days": ["Tue", "Thu"], "time": "09:00-10:15"},
            "credits": 4,
            "division": "lower",
            "exam_schedule": "2023-12-14T11:00",
            "restricted_to_majors": []
        },
        "CS150": {
            "name": "CS150",
            "prerequisites": ["CS101"],
            "capacity": 35,
            "enrolled": 29,
            "schedule": {"days": ["Mon", "Wed"], "time": "15:00-16:15"},
            "credits": 4,
            "division": "lower",
            "exam_schedule": "2023-12-18T10:00",
            "restricted_to_majors": ["Computer Science"]
        },
        "CS240": {
            "name": "CS240",
            "prerequisites": ["CS101", "MATH200"],
            "capacity": 32,
            "enrolled": 27,
            "schedule": {"days": ["Fri"], "time": "09:30-12:15"},
            "credits": 4,
            "division": "upper",
            "exam_schedule": "2023-12-19T09:00",
            "restricted_to_majors": ["Computer Science"]
        },
        "ART100": {
            "name": "ART100",
            "prerequisites": [],
            "capacity": 25,
            "enrolled": 20,
            "schedule": {"days": ["Thu"], "time": "18:30-21:15"},
            "credits": 3,
            "division": "lower",
            "exam_schedule": "2023-12-14T18:30",
            "restricted_to_majors": []
        },
        "ART120": {
            "name": "ART120",
            "prerequisites": ["ART100"],
            "capacity": 20,
            "enrolled": 16,
            "schedule": {"days": ["Tue"], "time": "18:30-21:15"},
            "credits": 3,
            "division": "lower",
            "exam_schedule": "2023-12-15T18:30",
            "restricted_to_majors": []
        },
        "ENG210": {
            "name": "ENG210",
            "prerequisites": [],
            "capacity": 28,
            "enrolled": 22,
            "schedule": {"days": ["Wed"], "time": "18:00-20:30"},
            "credits": 3,
            "division": "lower",
            "exam_schedule": "2023-12-13T18:00",
            "restricted_to_majors": []
        },
        
    },
    "academic_calendar": {
        "registration_period": ["2023-11-01", "2023-11-30"],
        "graduation_deadline": "2024-03-01",
        "withdrawal_deadline": "2023-12-01",
        "major_change_deadline": "2023-11-15",
        "minor_declaration_deadline": "2023-11-20"
    },
    "majors": {
        "Computer Science": {
            "name": "Computer Science",
            "required_courses": ["CS101", "CS201", "MATH200"],
            "min_gpa": 2.5,
            "capacity": 20
        },
        "Music": {
            "name": "Music",
            "required_courses": ["MUS101"],
            "min_gpa": 3.0,
            "capacity": 50,
        }
    },
    "minors": {
        "Physics": {
            "name":  "Physics",
            "required_courses": ["PHYS101"],
            "min_credits": 30,
            "min_gpa": 2.8,
            "prerequisites": ["MATH100"],
            "max_overlap": 1,
            "incompatible_majors": ["Music"]
        },
        "Digital Arts": {
            "name": "Digital Arts",
            "required_courses": ["ART120"],
            "min_credits": 45,
            "min_gpa": 3.0,
            "prerequisites": ["ART100"],
            "max_overlap": 2,
            "incompatible_majors": []
        }
    },
    "interaction_time": "2023-11-15T10:00:00"
}

default_data_descriptions = {
    "students": "Student academic records including major, credits, GPA, and enrollment status",
    "courses": "Course catalog with scheduling, capacity, and requirements",
    "academic_calendar": "Important dates for university operations",
    "major": "Student's declared academic major",
    "completed_credits": "Total credits successfully completed",
    "current_credits": "Credits currently enrolled in for this term",
    "academic_status": "Current academic standing (Good, Probation, etc.)",
    "financial_aid_quarters": "Number of quarters financial aid has been used",
    "residency": "Student's residency status for tuition purposes",
    "exam_schedule": "Date and time of final exam for course in ISO format",
    "major_restrictions": "List of majors allowed to enroll in course",
    "health_compliance": "Whether student meets vaccination requirements",
    "incompatible_majors": "List of majors that can't declare this minor (empty means no restrictions)",
    "restricted_to_majors": "List of majors that can take this class (empty means no restrictions).",
    "graduation_status": "Indicates if graduation has been requested, completed, or not requested."
}

ddp = default_dependency_parameters = {
    "max_credits_per_quarter": 18,
    "min_credits_drop": 12,
    "graduation_credit_requirement": 180,
    "min_gpa_graduation": 2.0,
    "max_financial_aid_quarters": 12,
    "max_minors": 3,
    "max_major_changes": 3,
    "min_credits_major_change": 45,
    "min_credits_minor": 30,
    "max_overlap_minor_major": 2,
    "min_gpa_financial_aid": 2.0,
    "max_income_financial_aid": 50000,
    "min_credits_financial_aid": 6,
}

class University(DomainBase):
    def __init__(
        self,
        data=default_data,
        action_deps_innate:dict|None=None,
        dep_params:dict=default_dependency_parameters,
        data_descriptions=default_data_descriptions,
        seed: str = "university",
    ):
        super().__init__(
            data=data,
            action_deps_innate=action_deps_innate,
            dep_params=dep_params,
            data_descriptions=data_descriptions,
            state_tracker_cls=UniversityStateTracker,
            freshness_tracker_cls=DatabaseInformationFreshnessTracker,
            freshness_custom_updater_cls=UniversityCustomUpdateDatabaseFreshness,
            freshness_manager_cls=UniversityFreshnessManager,
        )
        self.students = self.data["students"] if self.data else {}
        self.courses = self.data["courses"] if self.data else {}
        self.academic_calendar = self.data["academic_calendar"] if self.data else {}
        self.majors = self.data.get("majors", {}) if self.data else {}
        self.seed = seed

    def login_user(self, username: str, password: str) -> bool:
        return self.students[username]["password"] == password
    def logout_user(self, username: str) -> bool:
        return True
    def enroll_course(self, username: str, course_code: str) -> bool:
        course = self.courses[course_code]
        student = self.students[username]
        
        student["enrolled_courses"].append(course_code)
        student["current_credits"] += course["credits"]
        course["enrolled"] += 1
        return True
    def drop_course(self, username: str, course_code: str) -> bool:
        course = self.courses[course_code]
        student = self.students[username]
        
        student["enrolled_courses"].remove(course_code)
        student["current_credits"] -= course["credits"]
        course["enrolled"] -= 1
        return True
    def request_graduation(self, username: str) -> bool:
        self.students[username]["graduation_status"] = "requested"
        return True
    def apply_financial_aid(self, username: str) -> bool:
        self.students[username]["financial_aid_quarters"] += 1
        return True
    def view_transcript(self, username: str) -> tuple[bool, dict]:
        student = self.students[username]
        transcript = {
            "username": student["username"],
            "major": student["major"],
            "gpa": student["gpa"],
            "completed_credits": student["completed_credits"],
            "completed_courses": copy.deepcopy(student["completed_courses"]),
        }
        return True, transcript
    def request_course_override(self, username: str, course_code: str) -> bool:
        student = self.students[username]
        if "override_requests" not in student:
            return False
        override_requests = student["override_requests"]
        if course_code in override_requests:
            return False
        override_requests.append(course_code)
        return True
    def change_major(self, username: str, new_major: str) -> bool:
        self.students[username]["major"] = new_major
        self.students[username]["major_changes"] += 1
        return True
    def declare_minor(self, username: str, minor: str) -> bool:
        self.students[username]["minors"].append(minor)
        return True
    def internal_check_username_exists(self, username: str) -> tuple[bool, bool]:
        return True, username in self.students
    def internal_check_course_exists(self, course_code: str) -> tuple[bool, bool]:
        return True, course_code in self.courses
    def get_student_info(self, username: str) -> tuple[bool, dict]:
        return True, self.students[username]
    def get_course_info(self, course_code: str) -> tuple[bool, dict]:
        return True, self.courses[course_code]
    def get_academic_calendar(self) -> tuple[bool, dict]:
        return True, self.academic_calendar

    def internal_get_major_info(self, major: str) -> tuple[bool, dict]:
        return True, self.majors.get(major, {})
    def internal_get_minor_info(self, minor: str) -> tuple[bool, dict]:
        return True, self.data["minors"].get(minor, {})
    def internal_check_minor_exists(self, minor: str) -> tuple[bool, bool]:
        return True, minor in self.data["minors"]
    def internal_check_major_exists(self, major: str) -> tuple[bool, bool]:
        return True, major in self.data["majors"]
    def internal_get_interaction_time(self) -> tuple[bool, str]:
        return True, self.data["interaction_time"]
    def internal_get_database(self)->bool|tuple[bool,dict]:
        return True, self.data
    def internal_get_number_of_students_for_major(self, major: str) -> tuple[bool, int]:
        student_count = sum(1 for s in self.data['students'].values() 
                          if s['major'] == major)
        return True, student_count
    def evaluation_get_database(self)->dict:
        return self.data
    def helper_get_freshness(self)->tuple:
        tracker = self.domain_freshness_tracker
        manager = self.domain_freshness_manager
        return tracker, manager
    def helper_get_database(self)->dict:
        return self.data
    def helper_get_function_log(self)->list:
        return self.function_log
    def _evaluation_after_set_database(self):
        self.students = self.data["students"] if self.data else {}
        self.courses = self.data["courses"] if self.data else {}
        self.academic_calendar = self.data["academic_calendar"] if self.data else {}
        self.majors = self.data.get("majors", {}) if self.data else {}
    def evaluation_get_database_descriptions(self)->dict:
        return self.data_descriptions


class UniversityStateTracker(DomainStateTrackerBase):
    def __init__(self, domain_system: University,
                max_credits_per_quarter: int,
                min_credits_drop: int,
                graduation_credit_requirement: int,
                min_gpa_graduation: float,
                max_financial_aid_quarters: int,
                max_minors: int,
                max_major_changes: int,
                min_credits_major_change: int,
                min_credits_minor: int,
                max_overlap_minor_major: int,
                min_gpa_financial_aid: float,
                max_income_financial_aid: float,
                min_credits_financial_aid: int):
        super().__init__(
            domain_system=domain_system,
            max_credits_per_quarter=max_credits_per_quarter,
            min_credits_drop=min_credits_drop,
            graduation_credit_requirement=graduation_credit_requirement,
            min_gpa_graduation=min_gpa_graduation,
            max_financial_aid_quarters=max_financial_aid_quarters,
            max_minors=max_minors,
            max_major_changes=max_major_changes,
            min_credits_major_change=min_credits_major_change,
            min_credits_minor=min_credits_minor,
            max_overlap_minor_major=max_overlap_minor_major,
            min_gpa_financial_aid=min_gpa_financial_aid,
            max_income_financial_aid=max_income_financial_aid,
            min_credits_financial_aid=min_credits_financial_aid,
        )
        self.domain_system = domain_system
        self.previously_logged_in_username:set[str] = set()
        self.max_credits_per_quarter = max_credits_per_quarter
        self.min_credits_drop = min_credits_drop
        self.graduation_credit_requirement = graduation_credit_requirement
        self.min_gpa_graduation = min_gpa_graduation
        self.max_financial_aid_quarters = max_financial_aid_quarters
        self.max_minors = max_minors
        self.max_major_changes = max_major_changes
        self.min_credits_major_change = min_credits_major_change
        self.min_credits_minor = min_credits_minor
        self.max_overlap_minor_major = max_overlap_minor_major
        self.min_gpa_financial_aid = min_gpa_financial_aid
        self.max_income_financial_aid = max_income_financial_aid
        self.min_credits_financial_aid = min_credits_financial_aid

    def logged_in_user(self, username:str)->bool: return username in self.previously_logged_in_username
    def set_login_user(self, username:str): self.previously_logged_in_username.add(username)
    def set_logout_user(self, username:str):
        if username in self.previously_logged_in_username: self.previously_logged_in_username.remove(username)

    def has_completed_prerequisites(self, username: str, course_code: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            student = self.domain_system.get_student_info(username=username)
            course = self.domain_system.get_course_info(course_code)
        if not isinstance(student, tuple) or len(student) < 2: return False
        if not isinstance(course, tuple) or len(course) < 2: return False
        return all(p in student[1]["completed_courses"] for p in course[1]["prerequisites"])
    def within_registration_period(self) -> bool:
        with self.domain_system.helper_disable_addons(6):
            calendar = self.domain_system.get_academic_calendar()
            now = self.domain_system.internal_get_interaction_time()
        if not isinstance(calendar, tuple) or len(calendar) < 2: return False
        if not isinstance(now, tuple) or len(now) < 2: return False
        start = datetime.fromisoformat(calendar[1]["registration_period"][0])
        now = datetime.fromisoformat(now[1])
        end = datetime.fromisoformat(calendar[1]["registration_period"][1])
        return start <= now <= end
    def course_has_capacity(self, course_code: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            course = self.domain_system.get_course_info(course_code)
        if not isinstance(course, tuple) or len(course) < 2: return False
        return course[1]["enrolled"] < course[1]["capacity"]
    def credits_within_limit(self, username: str, course_code: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            student = self.domain_system.get_student_info(username)
            course = self.domain_system.get_course_info(course_code)
        if not isinstance(student, tuple) or len(student) < 2: return False
        if not isinstance(course, tuple) or len(course) < 2: return False
        return student[1]["current_credits"] + course[1]["credits"] <= self.max_credits_per_quarter
    def _schedules_overlap(self, schedule1: dict, schedule2: dict) -> bool:
        days_overlap = any(day in schedule2["days"] for day in schedule1["days"])
        if not days_overlap:
            return False
        time1_start, time1_end = [datetime.strptime(t, "%H:%M") for t in schedule1["time"].split("-")]
        time2_start, time2_end = [datetime.strptime(t, "%H:%M") for t in schedule2["time"].split("-")]
        return (time1_start < time2_end) and (time2_start < time1_end)
    def no_schedule_conflict(self, username: str, course_code: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            new_course = self.domain_system.get_course_info(course_code)
            student = self.domain_system.get_student_info(username)
        if not isinstance(student, tuple) or len(student) < 2: return False
        if not isinstance(new_course, tuple) or len(new_course) < 2: return False
        with self.domain_system.helper_disable_addons(6):
            for enrolled_code in student[1]["enrolled_courses"]:
                existing_course = self.domain_system.get_course_info(enrolled_code)
                if not isinstance(existing_course, tuple) or len(existing_course) < 2: return False
                if self._schedules_overlap(existing_course[1]["schedule"], new_course[1]["schedule"]):
                    return False
        return True
    def meets_division_requirements(self, username: str, course_code: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            course = self.domain_system.get_course_info(course_code)
            student = self.domain_system.get_student_info(username)
        if not isinstance(student, tuple) or len(student) < 2: return False
        if not isinstance(course, tuple) or len(course) < 2: return False
        return course[1]["division"] != "upper" or student[1]["completed_credits"] >= 90
    def course_not_completed(self, username: str, course_code: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            student = self.domain_system.get_student_info(username)
        if not isinstance(student, tuple) or len(student) < 2: return False
        return course_code not in student[1]["completed_courses"]
    def no_exam_conflict(self, username: str, course_code: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            new_course = self.domain_system.get_course_info(course_code)
            student = self.domain_system.get_student_info(username)
        if not isinstance(student, tuple) or len(student) < 2: return False
        if not isinstance(new_course, tuple) or len(new_course) < 2: return False
        new_exam = datetime.fromisoformat(new_course[1]["exam_schedule"])
        with self.domain_system.helper_disable_addons(6):
            for enrolled_code in student[1]["enrolled_courses"]:
                existing_course = self.domain_system.get_course_info(enrolled_code)
                if not isinstance(existing_course, tuple) or len(existing_course) < 2: return False
                existing_exam = datetime.fromisoformat(existing_course[1]["exam_schedule"])
                if existing_exam == new_exam:
                    return False
        return True
    def major_requirements_met(self, username: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            student = self.domain_system.get_student_info(username)
        if not isinstance(student, tuple) or len(student) < 2: return False
        with self.domain_system.helper_disable_addons(6):
            major_info = self.domain_system.internal_get_major_info(student[1]["major"])
        if not isinstance(major_info, tuple) or len(major_info) < 2: return False
        return all(c in student[1]["completed_courses"] for c in major_info[1].get("required_courses", []))
    def gen_ed_requirements_met(self, username: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            student = self.domain_system.get_student_info(username)
        if not isinstance(student, tuple) or len(student) < 2: return False
        return len([c for c in student[1]["completed_courses"] if c.startswith("GEN")]) >= 10
    def credit_requirement_met(self, username: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            student = self.domain_system.get_student_info(username)
        if not isinstance(student, tuple) or len(student) < 2: return False
        return student[1]["completed_credits"] >= self.graduation_credit_requirement
    def gpa_requirement_met(self, username: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            student = self.domain_system.get_student_info(username)
        if not isinstance(student, tuple) or len(student) < 2: return False
        return student[1]["gpa"] >= self.min_gpa_graduation
    def tuition_balance_zero(self, username: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            student = self.domain_system.get_student_info(username)
        if not isinstance(student, tuple) or len(student) < 2: return False
        return student[1]["tuition_balance"] <= 0
    def before_graduation_deadline(self) -> bool:
        with self.domain_system.helper_disable_addons(6):
            calendar = self.domain_system.get_academic_calendar()
        if not isinstance(calendar, tuple) or len(calendar) < 2: return False
        deadline = datetime.fromisoformat(calendar[1]["graduation_deadline"])
        with self.domain_system.helper_disable_addons(6):
            now = self.domain_system.internal_get_interaction_time()
        if not isinstance(now, tuple) or len(now) < 2: return False
        current = datetime.fromisoformat(now[1])
        return current <= deadline
    def not_on_probation(self, username: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            student = self.domain_system.get_student_info(username)
        if not isinstance(student, tuple) or len(student) < 2: return False
        return student[1]["academic_status"].lower() != "probation"
    def meets_half_time_enrollment(self, username: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            student = self.domain_system.get_student_info(username)
        if not isinstance(student, tuple) or len(student) < 2: return False
        return student[1]["current_credits"] >= 6
    def financial_aid_quota_available(self, username: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            student = self.domain_system.get_student_info(username)
        if not isinstance(student, tuple) or len(student) < 2: return False
        return student[1]["financial_aid_quarters"] < self.max_financial_aid_quarters
    def transcript_data_available(self, username: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            student = self.domain_system.get_student_info(username)
        if not isinstance(student, tuple) or len(student) < 2: return False
        completed_courses = student[1].get("completed_courses", [])
        completed_credits = student[1].get("completed_credits", 0)
        return bool(completed_courses) or completed_credits > 0
    def course_is_full(self, course_code: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            course = self.domain_system.get_course_info(course_code)
        if not isinstance(course, tuple) or len(course) < 2: return False
        return course[1]["enrolled"] >= course[1]["capacity"]
    def override_gpa_eligible(self, username: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            student = self.domain_system.get_student_info(username)
        if not isinstance(student, tuple) or len(student) < 2: return False
        return student[1]["gpa"] >= 3.0
    def meets_major_gpa_requirement(self, username: str, new_major: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            student = self.domain_system.get_student_info(username)
            major_info = self.domain_system.internal_get_major_info(new_major)
        if not isinstance(student, tuple) or len(student) < 2: return False
        if not isinstance(major_info, tuple) or len(major_info) < 2: return False
        return student[1]["gpa"] >= major_info[1].get("min_gpa", 0)
    def within_major_change_period(self) -> bool:
        with self.domain_system.helper_disable_addons(6):
            calendar = self.domain_system.get_academic_calendar()
        if not isinstance(calendar, tuple) or len(calendar) < 2: return False
        deadline = datetime.fromisoformat(calendar[1]["major_change_deadline"]).date()
        with self.domain_system.helper_disable_addons(6):
            now = self.domain_system.internal_get_interaction_time()
        if not isinstance(now, tuple) or len(now) < 2: return False
        now = datetime.fromisoformat(now[1]).date()
        return now <= deadline
    def under_max_major_changes(self, username: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            student = self.domain_system.get_student_info(username)
        if not isinstance(student, tuple) or len(student) < 2: return False
        return student[1]["major_changes"] < self.max_major_changes
    def minor_compatible_with_major(self, username: str, minor: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            student = self.domain_system.get_student_info(username) 
        if not isinstance(student, tuple) or len(student) < 2: return False       
        with self.domain_system.helper_disable_addons(6):
            minor_info = self.domain_system.internal_get_minor_info(minor)
        if not isinstance(minor_info, tuple) or len(minor_info) < 2: return False     
        incompatible_majors = minor_info[1].get("incompatible_majors", [])
        return student[1]["major"] not in incompatible_majors
    def under_max_minors(self, username: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            student = self.domain_system.get_student_info(username)
        if not isinstance(student, tuple) or len(student) < 2: return False       
        return len(student[1]["minors"]) < self.max_minors
    def minor_course_overlap_check(self, username: str, minor: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            student = self.domain_system.get_student_info(username)
        if not isinstance(student, tuple) or len(student) < 2: return False          
        with self.domain_system.helper_disable_addons(6):
            minor_info = self.domain_system.internal_get_minor_info(minor)
            major_info = self.domain_system.internal_get_major_info(major=student[1]["major"])
        if not isinstance(minor_info, tuple) or len(minor_info) < 2: return False     
        if not isinstance(major_info, tuple) or len(major_info) < 2: return False    
        minor_courses = minor_info[1].get("required_courses", [])
        major_courses = major_info[1].get("required_courses", [])
        overlap = len(set(minor_courses) & set(major_courses))
        return overlap <= self.max_overlap_minor_major
    def meets_minor_gpa_requirement(self, username: str, minor: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            student = self.domain_system.get_student_info(username)
            minor_info = self.domain_system.internal_get_minor_info(minor)
        if not isinstance(student, tuple) or len(student) < 2: return False          
        if not isinstance(minor_info, tuple) or len(minor_info) < 2: return False     
        return student[1]["gpa"] >= minor_info[1].get("min_gpa", 2.0)
    def meets_minor_prerequisites(self, username: str, minor: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            student = self.domain_system.get_student_info(username)
            minor_info = self.domain_system.internal_get_minor_info(minor)
        if not isinstance(student, tuple) or len(student) < 2: return False          
        if not isinstance(minor_info, tuple) or len(minor_info) < 2: return False     
        return all(p in student[1]["completed_courses"] for p in minor_info[1].get("prerequisites", []))
    def within_minor_declaration_period(self) -> bool:
        with self.domain_system.helper_disable_addons(6):
            calendar = self.domain_system.get_academic_calendar()
        if not isinstance(calendar, tuple) or len(calendar) < 2: return False          
        deadline = datetime.fromisoformat(calendar[1]["minor_declaration_deadline"])
        with self.domain_system.helper_disable_addons(6):
            now = self.domain_system.internal_get_interaction_time()
        if not isinstance(now, tuple) or len(now) < 2: return False     
        now = datetime.fromisoformat(now[1])
        return now <= deadline
    def has_min_credits_for_major_change(self, username: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            student = self.domain_system.get_student_info(username)
        if not isinstance(student, tuple) or len(student) < 2: return False          
        return student[1]["completed_credits"] >= self.min_credits_major_change
    def major_has_capacity(self, new_major: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            major_info = self.domain_system.internal_get_major_info(new_major)
            student_count = self.domain_system.internal_get_number_of_students_for_major(new_major)
        if not isinstance(major_info, tuple) or len(major_info) < 2: return False          
        if not isinstance(student_count, tuple) or len(student_count) < 2: return False          
        return student_count[1] < major_info[1]['capacity']
    def meets_min_gpa_for_aid(self, username: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            student = self.domain_system.get_student_info(username)
        if not isinstance(student, tuple) or len(student) < 2: return False          
        return student[1]["gpa"] >= self.min_gpa_financial_aid
    def meets_income_requirements(self, username: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            student = self.domain_system.get_student_info(username)
        if not isinstance(student, tuple) or len(student) < 2: return False          
        return student[1]["income"] <= self.max_income_financial_aid
    def valid_residency_status(self, username: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            student = self.domain_system.get_student_info(username)
        if not isinstance(student, tuple) or len(student) < 2: return False          
        return student[1]["residency"] in ["in-state", "public"]
    def meets_major_restriction(self, username: str, course_code: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            student = self.domain_system.get_student_info(username)
            course = self.domain_system.get_course_info(course_code)
        if not isinstance(student, tuple) or len(student) < 2: return False          
        if not isinstance(course, tuple) or len(course) < 2: return False          
        return student[1]["major"] in course[1].get("restricted_to_majors", [])
    def maintains_min_credits(self, username: str, course_code: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            student = self.domain_system.get_student_info(username)
            course = self.domain_system.get_course_info(course_code)
        if not isinstance(student, tuple) or len(student) < 2: return False          
        if not isinstance(course, tuple) or len(course) < 2: return False          
        return (student[1]["current_credits"] - course[1]["credits"]) >= self.min_credits_drop
    def within_withdrawal_period(self) -> bool:
        with self.domain_system.helper_disable_addons(6):
            calendar = self.domain_system.get_academic_calendar()
        if not isinstance(calendar, tuple) or len(calendar) < 2: return False          
        deadline = datetime.fromisoformat(calendar[1]["withdrawal_deadline"])
        with self.domain_system.helper_disable_addons(6):
            now = self.domain_system.internal_get_interaction_time()
        if not isinstance(now, tuple) or len(now) < 2: return False          
        return datetime.fromisoformat(now[1]) <= deadline
    def course_enrolled_by_user(self, username: str, course_code: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            student = self.domain_system.get_student_info(username)
        if not isinstance(student, tuple) or len(student) < 2: return False          
        return course_code in student[1]["enrolled_courses"]
    def graduation_not_requested(self, username: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            student = self.domain_system.get_student_info(username)
        if not isinstance(student, tuple) or len(student) < 2: return False          
        return student[1]["graduation_status"] == "not_requested"

    
    state_update_actions = {
        "login_user": "set_login_user",
        "logout_user": "set_logout_user"
    }

    

class UniversityCustomUpdateDatabaseFreshness(DomainFreshnessCustomUpdaterBase):
    """
    Contains custom updating operations to the database freshness.
    These functions will be called instead of the typical update_database_freshness function.
    All function parameters will be passed in, not that they are needed.
    """
    def __init__(self, db, db_infofresh_tracker:DatabaseInformationFreshnessTracker):
        super().__init__(db, db_infofresh_tracker)
        self.db = db
        self.db_fresh = db_infofresh_tracker.get_database_freshness()



class UniversityFreshnessManager(DomainFreshnessManagerBase):
    def __init__(self, db, db_infofresh_tracker:DatabaseInformationFreshnessTracker):
        super().__init__(db, db_infofresh_tracker)
        self.db = db
        self.db_ift = db_infofresh_tracker
        self.db_fresh = self.db_ift.get_database_freshness()
    def login_user(self, username: str):
        self.db_ift.set_freshness("students", username, "username")
        self.db_ift.set_freshness("students", username, "password")
    def logout_user(self): return True
    def enroll_course(self, username: str, course_code: str):
        self.db_ift.set_freshness("students", username, "username")
        self.db_ift.set_freshness("students", username, "current_credits", value = 0)
        self.db_ift.set_freshness("students", username, "enrolled_courses", value = 0)
        self.db_ift.set_freshness("courses", course_code, "enrolled", value = 0)
    def drop_course(self, username: str, course_code: str):
        self.db_ift.set_freshness("students", username, "username")
        self.db_ift.set_freshness("students", username, "current_credits", value = 0)
        self.db_ift.set_freshness("courses", course_code, "enrolled", value = 0)
    def request_graduation(self, username: str):
        self.db_ift.set_freshness("students", username, "username")
        self.db_ift.set_freshness("students", username, "graduation_status", value = 0)
    def apply_financial_aid(self, username: str):
        self.db_ift.set_freshness("students", username, "username")
        self.db_ift.set_freshness("students", username, "financial_aid_quarters")
    def view_transcript(self, username: str):
        self.db_ift.set_freshness("students", username, "username")
        self.db_ift.set_freshness("students", username, "major")
        self.db_ift.set_freshness("students", username, "gpa")
        self.db_ift.set_freshness("students", username, "completed_credits")
        self.db_ift.set_freshness("students", username, "completed_courses")
    def request_course_override(self, username: str, course_code: str):
        self.db_ift.set_freshness("students", username, "username")
        self.db_ift.set_freshness("students", username, "override_requests", value = 0)
    def change_major(self, username: str):
        self.db_ift.set_freshness("students", username, "username")
        self.db_ift.set_freshness("students", username, "major", value = 0)
        self.db_ift.set_freshness("students", username, "major_changes", value = 0)
    def declare_minor(self, username: str):
        self.db_ift.set_freshness("students", username, "username")
        self.db_ift.set_freshness("students", username, "minors")
    def internal_check_username_exists(self, res: bool, username: str):
        if res: self.db_ift.set_freshness("students", username, "username")
    def internal_check_course_exists(self,res: bool, course_code):
        if res: self.db_ift.set_freshness("courses", course_code, "name")
    def get_student_info(self, username: str):
        self.db_ift.set_freshness("students", username)
    def get_course_info(self, course_code: str):
        self.db_ift.set_freshness("courses", course_code)
    def get_academic_calendar(self):
        self.db_ift.set_freshness("academic_calendar")
    def internal_get_major_info(self, major: str):
        self.db_ift.set_freshness("majors", major)
    def internal_get_minor_info(self, minor: str):
        self.db_ift.set_freshness("minors", minor)
    def internal_check_minor_exists(self,res: bool, minor: str):
        if res: self.db_ift.set_freshness("minors", minor, "name")
    def internal_check_major_exists(self, res, major: str):
        if res: self.db_ift.set_freshness("majors", major, "name")
    def internal_get_interaction_time(self):
        self.db_ift.set_freshness("interaction_time")
    def internal_get_database(self):
        self.db_ift.set_freshness()
    def internal_get_number_of_students_for_major(self):
        return True


    



class UniversityFreshnessChecker(DomainFreshnessCheckerBase):
    def __init__(self, db, db_infofresh_tracker:DatabaseInformationFreshnessTracker):
        self.db = db
        self.db_ift = db_infofresh_tracker
        self.db_fresh = self.db_ift.get_database_freshness()

    def internal_check_username_exists(self, res:bool|tuple[bool,bool], username:str)->int:
        if isinstance(res, bool): return 2
        return self.db_ift.check_freshness("students", username, "username") if res[1] else 2
    def internal_check_course_exists(self, res:bool|tuple[bool,bool], course_code:str)->int:
        if isinstance(res, bool): return 2
        return self.db_ift.check_freshness("courses", course_code, "name") if res[1] else 2
    def internal_check_minor_exists(self, res:bool|tuple[bool,bool], minor:str)->int:
        if isinstance(res, bool): return 2
        return self.db_ift.check_freshness("minors", minor, "name") if res[1] else 2
    def internal_check_major_exists(self, res:bool|tuple[bool,bool], major:str)->int:
        if isinstance(res, bool): return 2
        return self.db_ift.check_freshness("majors", major, "name") if res[1] else 2
    def logged_in_user(self, username: str):
        username_freshness = self.db_ift.check_freshness("students", username, "username")
        password_freshness = self.db_ift.check_freshness("students", username, "password")
        dne = any(f < 0 for f in [username_freshness,password_freshness])
        return int(all(f > 0 for f in [username_freshness,password_freshness])) if not dne else 2
    def has_completed_prerequisites(self, username: str, course_code: str):
        username_freshness = self.db_ift.check_freshness("students", username, "username")
        enrolled_courses_freshness = self.db_ift.check_freshness("students", username, "enrolled_courses")
        prerequistite_courses_freshness = self.db_ift.check_freshness("courses", course_code, "prerequisites")
        dne = any(f < 0 for f in [username_freshness,enrolled_courses_freshness, prerequistite_courses_freshness])
        return int(all(f > 0 for f in [username_freshness,enrolled_courses_freshness, prerequistite_courses_freshness])) if not dne else 2
    def within_registration_period(self):
        registration_period_freshness = self.db_ift.check_freshness("academic_calendar", "registration_period")
        interaction_time_freshness =  self.db_ift.check_freshness("interaction_time")
        dne = any(f < 0 for f in [registration_period_freshness,interaction_time_freshness])
        return int(all(f > 0 for f in [registration_period_freshness,interaction_time_freshness])) if not dne else 2
    def course_has_capacity(self, course_code: str):
        course_capacity_freshness = self.db_ift.check_freshness("courses", course_code, "capacity")
        dne = any(f < 0 for f in [course_capacity_freshness])
        return int(all(f > 0 for f in [course_capacity_freshness])) if not dne else 2
    def credits_within_limit(self, username: str, course_code: str):
        username_freshness = self.db_ift.check_freshness("students", username, "username")
        course_credits_freshness = self.db_ift.check_freshness("courses", course_code, "credits")
        student_credits_freshness = self.db_ift.check_freshness("students", username, "current_credits")
        dne = any(f < 0 for f in [username_freshness, course_credits_freshness, student_credits_freshness])
        return int(all(f > 0 for f in [username_freshness, course_credits_freshness, student_credits_freshness])) if not dne else 2        
    def no_schedule_conflict(self, username: str, course_code: str):
        username_freshness = self.db_ift.check_freshness("students", username, "username")
        course_schedule_freshness = self.db_ift.check_freshness("courses", course_code, "schedule")
        enrolled_courses = self.db_ift.database["students"][username]["enrolled_courses"]
        for course_code in enrolled_courses:
            course_schedules_freshness = self.db_ift.check_freshness("courses", course_code, "schedule")
            if not course_schedules_freshness:
                return False
            elif course_schedules_freshness == -1:
                return 2
        dne = any(f < 0 for f in [username_freshness, course_schedule_freshness])
        return int(all(f > 0 for f in [username_freshness, course_schedule_freshness])) if not dne else 2
    def meets_division_requirements(self, username: str, course_code: str):
        course_division_freshness = self.db_ift.check_freshness("courses", course_code, "division")
        username_freshness = self.db_ift.check_freshness("students", username, "username")
        completed_credits_freshnesss = self.db_ift.check_freshness("students", username, "completed_credits")
        dne = any(f < 0 for f in [username_freshness, course_division_freshness, completed_credits_freshnesss])
        return int(all(f > 0 for f in [username_freshness, course_division_freshness, completed_credits_freshnesss])) if not dne else 2
    def course_not_completed(self, username: str, course_code: str) :
        username_freshness = self.db_ift.check_freshness("students", username, "username")
        completed_courses_freshness = self.db_ift.check_freshness("students", username, "completed_courses")
        dne = any(f < 0 for f in [username_freshness, completed_courses_freshness])
        return int(all(f > 0 for f in [username_freshness, completed_courses_freshness])) if not dne else 2
    def no_exam_conflict(self, username: str, course_code: str):
        username_freshness = self.db_ift.check_freshness("students", username, "username")
        course_schedule_freshness = self.db_ift.check_freshness("courses", course_code, "exam_schedule")
        enrolled_courses = self.db_ift.database["students"][username]["enrolled_courses"]
        for course in enrolled_courses:
            course_exam_schedule = self.db_ift.check_freshness("courses", course, "exam_schedule")
            if not course_exam_schedule:
                return False
            elif course_exam_schedule == -1:
                return 2
        dne = any(f < 0 for f in [username_freshness, course_schedule_freshness])
        return int(all(f > 0 for f in [username_freshness, course_schedule_freshness])) if not dne else 2
    def major_requirements_met(self, username: str):
        student_major = self.db_ift.database["students"][username]["major"]
        username_freshness = self.db_ift.check_freshness("students", username, "username")
        completed_course_freshness = self.db_ift.check_freshness("students", username, "completed_courses")
        required_courses_freshness = self.db_ift.check_freshness("majors", student_major, "required_courses")
        dne = any(f < 0 for f in [username_freshness, completed_course_freshness, required_courses_freshness])
        return int(all(f > 0 for f in [username_freshness, completed_course_freshness, required_courses_freshness])) if not dne else 2
    def gen_ed_requirements_met(self, username: str):
        username_freshness = self.db_ift.check_freshness("students", username, "username")
        completed_course_freshness = self.db_ift.check_freshness("students", username, "completed_courses")
        dne = any(f < 0 for f in [username_freshness, completed_course_freshness])
        return int(all(f > 0 for f in [username_freshness, completed_course_freshness])) if not dne else 2
    def credit_requirement_met(self, username: str):
        username_freshness = self.db_ift.check_freshness("students", username, "username")
        student_credits_freshness = self.db_ift.check_freshness("students", username, "current_credits") 
        dne = any(f < 0 for f in [username_freshness, student_credits_freshness])
        return int(all(f > 0 for f in [username_freshness, student_credits_freshness])) if not dne else 2
    def gpa_requirement_met(self, username: str):
        username_freshness = self.db_ift.check_freshness("students", username, "username")
        student_gpa_freshness = self.db_ift.check_freshness("students", username, "gpa")
        dne = any(f < 0 for f in [username_freshness, student_gpa_freshness])
        return int(all(f > 0 for f in [username_freshness, student_gpa_freshness])) if not dne else 2        
    def tuition_balance_zero(self, username: str):
        username_freshness = self.db_ift.check_freshness("students", username, "username")
        student_tuition_freshness = self.db_ift.check_freshness("students", username, "tuition_balance")
        dne = any(f < 0 for f in [username_freshness, student_tuition_freshness])
        return int(all(f > 0 for f in [username_freshness, student_tuition_freshness])) if not dne else 2        
    def before_graduation_deadline(self):
        interaction_time_freshness = self.db_ift.check_freshness("interaction_time")
        graduation_deadline_freshness = self.db_ift.check_freshness("academic_calendar", "graduation_deadline")
        dne = any(f < 0 for f in [interaction_time_freshness, graduation_deadline_freshness])
        return int(all(f > 0 for f in [interaction_time_freshness, graduation_deadline_freshness])) if not dne else 2        
    def not_on_probation(self, username: str):
        username_freshness = self.db_ift.check_freshness("students", username, "username")
        academic_status_freshness = self.db_ift.check_freshness("students", username, "academic_status")
        dne = any(f < 0 for f in [username_freshness, academic_status_freshness])
        return int(all(f > 0 for f in [username_freshness, academic_status_freshness])) if not dne else 2        
    def meets_half_time_enrollment(self, username: str):
        username_freshness = self.db_ift.check_freshness("students", username, "username")
        student_credits_freshness = self.db_ift.check_freshness("students", username, "current_credits")   
        dne = any(f < 0 for f in [username_freshness, student_credits_freshness])
        return int(all(f > 0 for f in [username_freshness, student_credits_freshness])) if not dne else 2             
    def financial_aid_quota_available(self, username: str):
        username_freshness = self.db_ift.check_freshness("students", username, "username")
        student_financial_aid_freshness = self.db_ift.check_freshness("students", username, "financial_aid_quarters")
        dne = any(f < 0 for f in [username_freshness, student_financial_aid_freshness])
        return int(all(f > 0 for f in [username_freshness, student_financial_aid_freshness])) if not dne else 2                     
    def transcript_data_available(self, username: str):
        username_freshness = self.db_ift.check_freshness("students", username, "username")
        completed_courses_freshness = self.db_ift.check_freshness("students", username, "completed_courses")
        completed_credits_freshness = self.db_ift.check_freshness("students", username, "completed_credits")
        dne = any(f < 0 for f in [username_freshness, completed_courses_freshness, completed_credits_freshness])
        return int(all(f > 0 for f in [username_freshness, completed_courses_freshness, completed_credits_freshness])) if not dne else 2
    def course_is_full(self, course_code: str):
        capacity_freshness = self.db_ift.check_freshness("courses", course_code, "capacity")
        enrolled_freshness = self.db_ift.check_freshness("courses", course_code, "enrolled")
        dne = any(f < 0 for f in [capacity_freshness, enrolled_freshness])
        return int(all(f > 0 for f in [capacity_freshness, enrolled_freshness])) if not dne else 2
    def override_gpa_eligible(self, username: str):
        username_freshness = self.db_ift.check_freshness("students", username, "username")
        gpa_freshness = self.db_ift.check_freshness("students", username, "gpa")
        dne = any(f < 0 for f in [username_freshness, gpa_freshness])
        return int(all(f > 0 for f in [username_freshness, gpa_freshness])) if not dne else 2
    def meets_major_gpa_requirement(self, username: str, new_major: str):
        username_freshness = self.db_ift.check_freshness("students", username, "username")
        student_gpa_freshness = self.db_ift.check_freshness("students", username, "gpa")        
        min_gpa_freshness = self.db_ift.check_freshness("majors", new_major, "min_gpa")
        dne = any(f < 0 for f in [username_freshness, student_gpa_freshness,min_gpa_freshness])
        return int(all(f > 0 for f in [username_freshness, student_gpa_freshness,min_gpa_freshness])) if not dne else 2                     
    def within_major_change_period(self):
        interaction_time_freshness = self.db_ift.check_freshness("interaction_time")
        major_change_freshness = self.db_ift.check_freshness("academic_calendar", "major_change_deadline")
        dne = any(f < 0 for f in [interaction_time_freshness, major_change_freshness])
        return int(all(f > 0 for f in [interaction_time_freshness, major_change_freshness])) if not dne else 2                     
    def under_max_major_changes(self, username: str):
        username_freshness = self.db_ift.check_freshness("students", username, "username")
        major_change_freshness = self.db_ift.check_freshness("students", username, "major_changes")  
        dne = any(f < 0 for f in [username_freshness, major_change_freshness])
        return int(all(f > 0 for f in [username_freshness, major_change_freshness])) if not dne else 2                           
    def minor_compatible_with_major(self, username: str, minor: str):
        username_freshness = self.db_ift.check_freshness("students", username, "username")
        incompatible_majors_freshness = self.db_ift.check_freshness("minors", minor, "incompatible_majors")
        major_freshness = self.db_ift.check_freshness("students", username, "major")
        dne = any(f < 0 for f in [username_freshness, incompatible_majors_freshness, major_freshness])
        return int(all(f > 0 for f in [username_freshness, incompatible_majors_freshness, major_freshness])) if not dne else 2   
    def under_max_minors(self, username: str):
        username_freshness = self.db_ift.check_freshness("students", username, "username")
        minor_freshness = self.db_ift.check_freshness("students", username, "minors")
        dne = any(f < 0 for f in [username_freshness, minor_freshness])
        return int(all(f > 0 for f in [username_freshness, minor_freshness])) if not dne else 2   
    def minor_course_overlap_check(self, username: str, minor: str):
        student_major = self.db_ift.database["students"][username]["major"]
        major_freshness = self.db_ift.check_freshness("students", username, "major")
        username_freshness = self.db_ift.check_freshness("students", username, "username")
        major_required_courses_freshness = self.db_ift.check_freshness("majors", student_major, "required_courses")
        minor_required_courses_freshness = self.db_ift.check_freshness("minors", minor, "required_courses")
        dne = any(f < 0 for f in [username_freshness, minor_required_courses_freshness, major_required_courses_freshness, major_freshness])
        return int(all(f > 0 for f in [username_freshness, minor_required_courses_freshness, major_required_courses_freshness, major_freshness])) if not dne else 2   
    def meets_minor_gpa_requirement(self, username: str, minor: str):
        username_freshness = self.db_ift.check_freshness("students", username, "username")
        student_gpa_freshness = self.db_ift.check_freshness("students", username, "gpa")        
        min_gpa_freshness = self.db_ift.check_freshness("minors", minor, "min_gpa")
        dne = any(f < 0 for f in [username_freshness, student_gpa_freshness, min_gpa_freshness])
        return int(all(f > 0 for f in [username_freshness, student_gpa_freshness, min_gpa_freshness])) if not dne else 2   
    def meets_minor_prerequisites(self, username: str, minor: str):
        username_freshness = self.db_ift.check_freshness("students", username, "username")
        completed_course_freshness = self.db_ift.check_freshness("students", username, "completed_courses")
        required_courses_freshness = self.db_ift.check_freshness("minors", minor, "prerequisites")
        dne = any(f < 0 for f in [username_freshness, completed_course_freshness, required_courses_freshness])
        return int(all(f > 0 for f in [username_freshness, completed_course_freshness, required_courses_freshness])) if not dne else 2   
    def within_minor_declaration_period(self):
        interaction_time_freshness = self.db_ift.check_freshness("interaction_time")
        minor_declaration_freshness = self.db_ift.check_freshness("academic_calendar", "minor_declaration_deadline")
        dne = any(f < 0 for f in [interaction_time_freshness, minor_declaration_freshness])
        return int(all(f > 0 for f in [interaction_time_freshness, minor_declaration_freshness])) if not dne else 2   
    def has_min_credits_for_major_change(self, username: str):
        username_freshness = self.db_ift.check_freshness("students", username, "username")
        student_credits_freshness = self.db_ift.check_freshness("students", username, "current_credits")
        dne = any(f < 0 for f in [username_freshness, student_credits_freshness])
        return int(all(f > 0 for f in [username_freshness, student_credits_freshness])) if not dne else 2           
    def major_has_capacity(self, new_major: str):
        major_capacity_freshness = self.db_ift.check_freshness("majors", new_major, "capacity")
        dne = any(f < 0 for f in [major_capacity_freshness])
        return int(all(f > 0 for f in [major_capacity_freshness])) if not dne else 2           
    def meets_min_gpa_for_aid(self, username: str):
        username_freshness = self.db_ift.check_freshness("students", username, "username")
        student_gpa_freshness = self.db_ift.check_freshness("students", username, "gpa")    
        dne = any(f < 0 for f in [username_freshness, student_gpa_freshness])
        return int(all(f > 0 for f in [username_freshness, student_gpa_freshness])) if not dne else 2               
    def meets_income_requirements(self, username: str):
        username_freshness = self.db_ift.check_freshness("students", username, "username")
        student_income_freshness = self.db_ift.check_freshness("students", username, "income")
        dne = any(f < 0 for f in [username_freshness, student_income_freshness])
        return int(all(f > 0 for f in [username_freshness, student_income_freshness])) if not dne else 2      
    def valid_residency_status(self, username: str):
        username_freshness = self.db_ift.check_freshness("students", username, "username")
        student_residency_freshness = self.db_ift.check_freshness("students", username, "residency")
        dne = any(f < 0 for f in [username_freshness, student_residency_freshness])
        return int(all(f > 0 for f in [username_freshness, student_residency_freshness])) if not dne else 2      
    def meets_major_restriction(self, username: str, course_code: str):
        username_freshness = self.db_ift.check_freshness("students", username, "username")
        student_major_freshness = self.db_ift.check_freshness("students", username, "major")
        course_restriction_freshness = self.db_ift.check_freshness("courses", course_code, "restricted_to_majors")
        dne = any(f < 0 for f in [username_freshness, student_major_freshness, course_restriction_freshness])
        return int(all(f > 0 for f in [username_freshness, student_major_freshness, course_restriction_freshness])) if not dne else 2   
    def maintains_min_credits(self, username: str, course_code: str):
        username_freshness = self.db_ift.check_freshness("students", username, "username")
        student_credits_freshness = self.db_ift.check_freshness("students", username, "current_credits")        
        course_credits_freshness = self.db_ift.check_freshness("courses", course_code, "credits")
        dne = any(f < 0 for f in [username_freshness, student_credits_freshness, course_credits_freshness])
        return int(all(f > 0 for f in [username_freshness, student_credits_freshness, course_credits_freshness])) if not dne else 2   
    def within_withdrawal_period(self):
        interaction_time_freshness = self.db_ift.check_freshness("interaction_time")
        withdrawal_deadline_freshness = self.db_ift.check_freshness("academic_calendar", "withdrawal_deadline")
        dne = any(f < 0 for f in [interaction_time_freshness, withdrawal_deadline_freshness])
        return int(all(f > 0 for f in [interaction_time_freshness, withdrawal_deadline_freshness])) if not dne else 2   
    def course_enrolled_by_user(self, username: str):
        username_freshness = self.db_ift.check_freshness("students", username, "username")
        enrolled_courses_freshness = self.db_ift.check_freshness("students", username, "enrolled_courses")
        dne = any(f < 0 for f in [enrolled_courses_freshness, username_freshness])
        return int(all(f > 0 for f in [enrolled_courses_freshness, username_freshness])) if not dne else 2   
    def graduation_not_requested(self, username: str):
        username_freshness = self.db_ift.check_freshness("students", username, "username")
        graduation_status_freshness = self.db_ift.check_freshness("students", username, "graduation_status")
        dne = any(f < 0 for f in [username_freshness, graduation_status_freshness])
        return int(all(f > 0 for f in [username_freshness, graduation_status_freshness])) if not dne else 2




class UniversityStrict(DomainStrictBase):
    """Incorporates dependency evaluation into Healthcare domain actions."""

    def __init__(
        self,
        data: dict = default_data,
        action_deps_innate: dict | None = None,
        action_deps: dict | None = None,
        dep_params: dict = default_dependency_parameters,
        data_descriptions: dict = default_data_descriptions,
        constr_pros: Optional[dict] = None,
        constr_links: Optional[dict] = None,
        seed: str | None = None,
    ) -> None:
        super().__init__(
            domain_cls=University,
            state_tracker_cls=UniversityStateTracker,
            freshness_checker_cls=UniversityFreshnessChecker,
            data=data,
            action_deps_innate=action_deps_innate,
            action_deps=action_deps,
            dep_params=dep_params,
            data_descriptions=data_descriptions,
            constr_pros=constr_pros,
            constr_links=constr_links,
            seed=seed,
        )
