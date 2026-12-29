from dishka import Provider, alias, provide
from dishka_ag2 import AG2Scope

from dashulya.database import Database
from dashulya.domain.groups import GroupRegistry, GroupRepository
from dashulya.domain.images import ImageGenerationQuota
from dashulya.main.config import Settings
from dashulya.storage.groups import GroupStore
from dashulya.storage.image_generations import ImageGenerationStore


class DomainProvider(Provider):
    scope = AG2Scope.APP

    registry = provide(GroupRegistry)
    repository = alias(GroupStore, provides=GroupRepository)

    @provide
    def groups(self, database: Database) -> GroupStore:
        return GroupStore(database)

    @provide
    def images(self, database: Database) -> ImageGenerationStore:
        return ImageGenerationStore(database)

    @provide
    def image_quota(
        self, store: ImageGenerationStore, settings: Settings
    ) -> ImageGenerationQuota:
        return ImageGenerationQuota(
            store,
            owner_user_id=settings.owner_user_id,
            user_limit=settings.image_user_daily_limit,
            chat_limit=settings.image_chat_daily_limit,
            timezone=settings.bot_timezone,
        )
