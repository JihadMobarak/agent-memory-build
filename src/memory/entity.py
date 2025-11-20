"""Entity Memory implementation for tracking entities and relationships."""

from typing import List, Dict, Optional
import json
import os
from anthropic import Anthropic


class EntityMemory:
    """
    Tracks entities (people, tools, topics) and their attributes/relations.
    Simple dict structure with JSON storage.
    """

    def __init__(self, storage_path: str = "entities.json", model: str = "claude-sonnet-4-20250514"):
        """
        Args:
            storage_path: Path to JSON storage file
            model: Claude model for entity extraction
        """
        self.storage_path = storage_path
        self.model = model
        self.entities: Dict[str, Dict] = {}
        self.relations: List[Dict] = []
        self.client = Anthropic()
        self._load_from_disk()

    def _load_from_disk(self) -> None:
        """Load entities from disk if file exists."""
        if os.path.exists(self.storage_path):
            try:
                with open(self.storage_path, "r") as f:
                    data = json.load(f)
                    self.entities = data.get("entities", {})
                    self.relations = data.get("relations", [])
            except Exception as e:
                print(f"Error loading entities: {e}")
                self.entities = {}
                self.relations = []

    def _save_to_disk(self) -> None:
        """Save entities to disk."""
        try:
            with open(self.storage_path, "w") as f:
                json.dump({
                    "entities": self.entities,
                    "relations": self.relations
                }, f, indent=2)
        except Exception as e:
            print(f"Error saving entities: {e}")

    def add_entity(self, entity_name: str, entity_type: str, attributes: Optional[Dict] = None) -> None:
        """
        Add or update an entity.

        Args:
            entity_name: Name of entity
            entity_type: Type (person, tool, topic, organization)
            attributes: Dictionary of entity attributes
        """
        if attributes is None:
            attributes = {}

        self.entities[entity_name] = {
            "type": entity_type,
            "attributes": attributes,
            "created": True
        }
        self._save_to_disk()

    def update_entity(self, entity_name: str, attributes: Dict) -> None:
        """
        Update entity attributes.

        Args:
            entity_name: Name of entity
            attributes: Updated attributes to merge
        """
        if entity_name in self.entities:
            self.entities[entity_name]["attributes"].update(attributes)
            self._save_to_disk()
        else:
            self.add_entity(entity_name, "unknown", attributes)

    def add_relation(self, entity1: str, relation: str, entity2: str) -> None:
        """
        Add relationship between entities.

        Args:
            entity1: First entity
            relation: Relationship description
            entity2: Second entity
        """
        # Check for duplicate
        for rel in self.relations:
            if (rel["entity1"] == entity1 and rel["relation"] == relation and rel["entity2"] == entity2):
                return

        self.relations.append({
            "entity1": entity1,
            "relation": relation,
            "entity2": entity2
        })
        self._save_to_disk()

    def get_entity(self, entity_name: str) -> Optional[Dict]:
        """
        Get entity details.

        Args:
            entity_name: Name of entity

        Returns:
            Entity info or None if not found
        """
        return self.entities.get(entity_name)

    def get_related(self, entity_name: str) -> List[Dict]:
        """
        Get entities related to this one.

        Args:
            entity_name: Entity to find relations for

        Returns:
            List of related entities with relations
        """
        related = []
        for rel in self.relations:
            if rel["entity1"] == entity_name:
                related.append({
                    "target": rel["entity2"],
                    "relation": rel["relation"],
                    "info": self.get_entity(rel["entity2"])
                })
            elif rel["entity2"] == entity_name:
                related.append({
                    "target": rel["entity1"],
                    "relation": f"is {rel['relation']} by",
                    "info": self.get_entity(rel["entity1"])
                })
        return related

    def extract_entities(self, text: str) -> List[Dict]:
        """
        Use LLM to extract entities from text.

        Args:
            text: Text to extract entities from

        Returns:
            List of extracted entities with types and attributes
        """
        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=1000,
                messages=[
                    {
                        "role": "user",
                        "content": f"""Extract all entities from this text. For each entity, provide:
1. Name
2. Type (person, tool, topic, organization, or other)
3. Key attributes mentioned

Format as JSON array with objects like {{"name": "...", "type": "...", "attributes": {{"key": "value"}}}}

Text: {text}"""
                    }
                ]
            )

            # Parse response
            try:
                response_text = response.content[0].text
                # Extract JSON from response
                import re
                json_match = re.search(r'\[.*\]', response_text, re.DOTALL)
                if json_match:
                    entities = json.loads(json_match.group())
                    # Store extracted entities
                    for entity in entities:
                        self.add_entity(
                            entity.get("name", "unknown"),
                            entity.get("type", "unknown"),
                            entity.get("attributes", {})
                        )
                    return entities
            except (json.JSONDecodeError, AttributeError):
                pass

            return []
        except Exception as e:
            print(f"Error extracting entities: {e}")
            return []

    def get_entity_context(self, entity_names: List[str]) -> str:
        """
        Get context about entities for inclusion in prompts.

        Args:
            entity_names: List of entity names

        Returns:
            Formatted context string
        """
        context_parts = []
        for name in entity_names:
            entity = self.get_entity(name)
            if entity:
                context_parts.append(f"{name} ({entity['type']}): {json.dumps(entity['attributes'])}")

                # Add relations
                relations = self.get_related(name)
                for rel in relations:
                    context_parts.append(f"  - {name} {rel['relation']} {rel['target']}")

        return "\n".join(context_parts) if context_parts else ""

    def get_stats(self) -> Dict:
        """Get entity memory statistics."""
        return {
            "total_entities": len(self.entities),
            "total_relations": len(self.relations),
            "entities_by_type": self._count_by_type()
        }

    def _count_by_type(self) -> Dict:
        """Count entities by type."""
        counts = {}
        for entity in self.entities.values():
            entity_type = entity.get("type", "unknown")
            counts[entity_type] = counts.get(entity_type, 0) + 1
        return counts
