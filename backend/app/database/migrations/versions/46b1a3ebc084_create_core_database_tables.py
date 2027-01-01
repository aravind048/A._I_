"""create core database tables

Revision ID: 46b1a3ebc084
Revises: 
Create Date: 2027-01-01 20:59:44.578457

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '46b1a3ebc084'
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""

    # 1. Organizations
    op.create_table(
        'organizations',
        sa.Column('id', sa.Uuid(), nullable=False),
        sa.Column('name', sa.String(length=200), nullable=False),
        sa.Column(
            'created_at',
            sa.DateTime(timezone=True),
            server_default=sa.text('now()'),
            nullable=False
        ),
        sa.PrimaryKeyConstraint('id', name=op.f('pk_organizations'))
    )

    # 2. Users
    op.create_table(
        'users',
        sa.Column('id', sa.Uuid(), nullable=False),
        sa.Column('email', sa.String(length=255), nullable=False),
        sa.Column('password_hash', sa.String(length=255), nullable=False),
        sa.Column('is_active', sa.Boolean(),
                  server_default='true', nullable=False),
        sa.Column(
            'created_at',
            sa.DateTime(timezone=True),
            server_default=sa.text('now()'),
            nullable=False
        ),
        sa.PrimaryKeyConstraint('id', name=op.f('pk_users'))
    )

    op.create_index(
        op.f('ix_users_email'),
        'users',
        ['email'],
        unique=True
    )

    # 3. Documents
    op.create_table(
        'documents',
        sa.Column('id', sa.Uuid(), nullable=False),
        sa.Column('organization_id', sa.Uuid(), nullable=False),
        sa.Column('uploaded_by', sa.Uuid(), nullable=False),
        sa.Column('filename', sa.String(length=255), nullable=False),
        sa.Column('storage_key', sa.String(length=500), nullable=False),
        sa.Column('sha256', sa.String(length=64), nullable=False),
        sa.Column('size_bytes', sa.BigInteger(), nullable=False),
        sa.Column('status', sa.String(length=20),
                  server_default='uploaded', nullable=False),
        sa.Column(
            'created_at',
            sa.DateTime(timezone=True),
            server_default=sa.text('now()'),
            nullable=False
        ),
        sa.Column(
            'updated_at',
            sa.DateTime(timezone=True),
            server_default=sa.text('now()'),
            nullable=False
        ),
        sa.Column('indexed_at', sa.DateTime(timezone=True), nullable=True),

        sa.CheckConstraint(
            "status IN ('uploaded', 'queued', 'processing', "
            "'indexed', 'failed', 'deleting', 'deleted')",
            name=op.f('ck_documents_valid_document_status')
        ),
        sa.CheckConstraint(
            'size_bytes > 0',
            name=op.f('ck_documents_positive_document_size')
        ),

        sa.ForeignKeyConstraint(
            ['organization_id'],
            ['organizations.id'],
            name=op.f('fk_documents_organization_id_organizations'),
            ondelete='RESTRICT'
        ),
        sa.ForeignKeyConstraint(
            ['uploaded_by'],
            ['users.id'],
            name=op.f('fk_documents_uploaded_by_users'),
            ondelete='RESTRICT'
        ),

        sa.PrimaryKeyConstraint('id', name=op.f('pk_documents')),

        # Unique storage key for each physical document.
        sa.UniqueConstraint(
            'storage_key',
            name=op.f('uq_documents_storage_key')
        )
    )

    # NEW: Allow duplicate content only when previous documents are deleted.
    op.create_index(
        'uq_documents_active_org_sha256',
        'documents',
        ['organization_id', 'sha256'],
        unique=True,
        postgresql_where=sa.text("status <> 'deleted'")
    )

    op.create_index(
        op.f('ix_documents_organization_id'),
        'documents',
        ['organization_id'],
        unique=False
    )

    op.create_index(
        op.f('ix_documents_uploaded_by'),
        'documents',
        ['uploaded_by'],
        unique=False
    )

    # 4. Memberships
    op.create_table(
        'memberships',
        sa.Column('id', sa.Uuid(), nullable=False),
        sa.Column('user_id', sa.Uuid(), nullable=False),
        sa.Column('organization_id', sa.Uuid(), nullable=False),
        sa.Column('role', sa.String(length=20),
                  server_default='member', nullable=False),
        sa.Column(
            'created_at',
            sa.DateTime(timezone=True),
            server_default=sa.text('now()'),
            nullable=False
        ),

        sa.CheckConstraint(
            "role IN ('admin', 'member', 'viewer')",
            name=op.f('ck_memberships_valid_membership_role')
        ),

        sa.ForeignKeyConstraint(
            ['organization_id'],
            ['organizations.id'],
            name=op.f('fk_memberships_organization_id_organizations'),
            ondelete='CASCADE'
        ),
        sa.ForeignKeyConstraint(
            ['user_id'],
            ['users.id'],
            name=op.f('fk_memberships_user_id_users'),
            ondelete='CASCADE'
        ),

        sa.PrimaryKeyConstraint('id', name=op.f('pk_memberships')),
        sa.UniqueConstraint(
            'user_id',
            'organization_id',
            name='uq_memberships_user_organization'
        )
    )

    op.create_index(
        op.f('ix_memberships_organization_id'),
        'memberships',
        ['organization_id'],
        unique=False
    )

    op.create_index(
        op.f('ix_memberships_user_id'),
        'memberships',
        ['user_id'],
        unique=False
    )

    # 5. Document chunks
    op.create_table(
        'document_chunks',
        sa.Column('id', sa.Uuid(), nullable=False),
        sa.Column('document_id', sa.Uuid(), nullable=False),
        sa.Column('chunk_index', sa.Integer(), nullable=False),
        sa.Column('page_number', sa.Integer(), nullable=True),
        sa.Column('content', sa.Text(), nullable=False),
        sa.Column('content_hash', sa.String(length=64), nullable=False),
        sa.Column(
            'created_at',
            sa.DateTime(timezone=True),
            server_default=sa.text('now()'),
            nullable=False
        ),

        # NEW: Chunk index cannot be negative.
        sa.CheckConstraint(
            'chunk_index >= 0',
            name=op.f('ck_document_chunks_non_negative_chunk_index')
        ),

        # NEW: Page number must be positive when provided.
        sa.CheckConstraint(
            'page_number IS NULL OR page_number > 0',
            name=op.f('ck_document_chunks_positive_page_number')
        ),

        sa.ForeignKeyConstraint(
            ['document_id'],
            ['documents.id'],
            name=op.f('fk_document_chunks_document_id_documents'),
            ondelete='CASCADE'
        ),

        sa.PrimaryKeyConstraint('id', name=op.f('pk_document_chunks')),
        sa.UniqueConstraint(
            'document_id',
            'chunk_index',
            name='uq_document_chunks_document_index'
        )
    )

    op.create_index(
        op.f('ix_document_chunks_document_id'),
        'document_chunks',
        ['document_id'],
        unique=False
    )

    # 6. Ingestion jobs
    op.create_table(
        'ingestion_jobs',
        sa.Column('id', sa.Uuid(), nullable=False),
        sa.Column('document_id', sa.Uuid(), nullable=False),
        sa.Column('status', sa.String(length=20),
                  server_default='queued', nullable=False),
        sa.Column('attempts', sa.Integer(),
                  server_default='0', nullable=False),
        sa.Column('error_message', sa.Text(), nullable=True),
        sa.Column('started_at', sa.DateTime(timezone=True), nullable=True),
        sa.Column('completed_at', sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            'created_at',
            sa.DateTime(timezone=True),
            server_default=sa.text('now()'),
            nullable=False
        ),

        sa.CheckConstraint(
            "status IN ('queued', 'running', 'completed', 'failed')",
            name=op.f('ck_ingestion_jobs_valid_ingestion_status')
        ),
        sa.CheckConstraint(
            'attempts >= 0',
            name=op.f('ck_ingestion_jobs_non_negative_attempts')
        ),

        sa.ForeignKeyConstraint(
            ['document_id'],
            ['documents.id'],
            name=op.f('fk_ingestion_jobs_document_id_documents'),
            ondelete='CASCADE'
        ),

        sa.PrimaryKeyConstraint('id', name=op.f('pk_ingestion_jobs'))
    )

    op.create_index(
        op.f('ix_ingestion_jobs_document_id'),
        'ingestion_jobs',
        ['document_id'],
        unique=False
    )

    # ### end Alembic commands ###


def downgrade() -> None:
    """Downgrade schema."""

    # 1. Remove ingestion jobs
    op.drop_index(
        op.f('ix_ingestion_jobs_document_id'),
        table_name='ingestion_jobs'
    )
    op.drop_table('ingestion_jobs')

    # 2. Remove document chunks
    op.drop_index(
        op.f('ix_document_chunks_document_id'),
        table_name='document_chunks'
    )
    op.drop_table('document_chunks')

    # 3. Remove memberships
    op.drop_index(
        op.f('ix_memberships_user_id'),
        table_name='memberships'
    )
    op.drop_index(
        op.f('ix_memberships_organization_id'),
        table_name='memberships'
    )
    op.drop_table('memberships')

    # 4. Remove documents
    op.drop_index(
        op.f('ix_documents_uploaded_by'),
        table_name='documents'
    )
    op.drop_index(
        op.f('ix_documents_organization_id'),
        table_name='documents'
    )

    # NEW: Remove partial unique index before dropping documents.
    op.drop_index(
        'uq_documents_active_org_sha256',
        table_name='documents'
    )

    op.drop_table('documents')

    # 5. Remove users
    op.drop_index(
        op.f('ix_users_email'),
        table_name='users'
    )
    op.drop_table('users')

    # 6. Remove organizations
    op.drop_table('organizations')

    # ### end Alembic commands ###
