from django.conf import settings
from django.db.models.signals import post_save
from django.dispatch import receiver

from .models import FarmerProfile


@receiver(post_save, sender=settings.AUTH_USER_MODEL)
def ensure_farmer_profile_exists(sender, instance, created, **kwargs):
    """Automatically create a FarmerProfile whenever a new user registers."""
    if created:
        FarmerProfile.objects.get_or_create(user=instance)
