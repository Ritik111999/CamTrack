"""Initial schema

Revision ID: 0001_initial
Revises:
Create Date: 2026-01-01 00:00:00
"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision = "0001_initial"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    # All tables are bootstrapped by SQLAlchemy create_all() on application
    # startup. Alembic is configured for future schema migrations.
    pass


def downgrade() -> None:
    pass
