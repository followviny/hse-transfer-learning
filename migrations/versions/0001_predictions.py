"""Store the output of each successful inference."""
from alembic import op
import sqlalchemy as sa

revision = "0001_predictions"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "predictions",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("plant", sa.String(80), nullable=False),
        sa.Column("condition", sa.String(120), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("model_version", sa.String(100), nullable=False),
        sa.Column("inference_ms", sa.Float(), nullable=False),
    )
    op.create_index("ix_predictions_plant", "predictions", ["plant"])


def downgrade() -> None:
    op.drop_table("predictions")
