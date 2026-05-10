"""
Database models for LeafSense Pro
"""
from flask_sqlalchemy import SQLAlchemy
from datetime import datetime

db = SQLAlchemy()

class User(db.Model):
    __tablename__ = "users"
    id              = db.Column(db.String(36), primary_key=True)
    display_name    = db.Column(db.String(120), nullable=False)
    email           = db.Column(db.String(255), unique=True, nullable=False)
    password_hash   = db.Column(db.String(512), nullable=True)
    role            = db.Column(db.String(50), default="farmer")
    institution     = db.Column(db.String(255), nullable=True)
    auth_method     = db.Column(db.String(30), default="email")   # email | internet_identity
    ii_principal    = db.Column(db.String(255), unique=True, nullable=True)
    created_at      = db.Column(db.DateTime, default=datetime.utcnow)
    last_login      = db.Column(db.DateTime, nullable=True)
    predictions     = db.relationship("Prediction", backref="user", lazy=True)

    @property
    def prediction_count(self):
        return len(self.predictions)

    @property
    def role_display(self):
        return {
            "farmer": "Farmer / Grower",
            "researcher": "Research Scientist",
            "agronomist": "Agronomist",
            "student": "Graduate Student",
            "extension": "Extension Officer",
        }.get(self.role, self.role.title())


class Prediction(db.Model):
    __tablename__ = "predictions"
    id              = db.Column(db.String(36), primary_key=True)
    user_id         = db.Column(db.String(36), db.ForeignKey("users.id"), nullable=True)
    image_filename  = db.Column(db.String(512), nullable=False)
    disease_class   = db.Column(db.String(255), nullable=False)
    display_name    = db.Column(db.String(255), nullable=False)
    confidence      = db.Column(db.Float, nullable=False)
    crop            = db.Column(db.String(128), nullable=True)
    severity        = db.Column(db.String(50), nullable=True)
    pathogen        = db.Column(db.String(255), nullable=True)
    notes           = db.Column(db.Text, nullable=True)
    created_at      = db.Column(db.DateTime, default=datetime.utcnow)

    @property
    def is_healthy(self):
        return "healthy" in self.disease_class.lower()

    @property
    def confidence_display(self):
        return f"{self.confidence:.1f}%"

    @property
    def severity_class(self):
        s = (self.severity or "").lower()
        if "high" in s:    return "high"
        if "moderate" in s: return "moderate"
        if "none" in s:    return "healthy"
        return "low"

    @property
    def created_display(self):
        return self.created_at.strftime("%b %d, %Y %H:%M")


def init_db(app):
    with app.app_context():
        db.create_all()
