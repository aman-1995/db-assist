"""
Centralized prompt management system.

This module provides a centralized system for loading, managing, and caching
prompts for all agents, eliminating code duplication and providing consistent
prompt handling across the application.
"""

import os
import yaml
import json
from typing import Dict, Any, Optional, Tuple, List
from pathlib import Path
import logging
from functools import lru_cache
from datetime import datetime, timezone

logger = logging.getLogger(__name__)


class PromptManager:
    """
    Centralized prompt manager for loading and managing agent prompts.
    
    This class provides a single point of access for all prompt-related operations,
    including loading from YAML files, caching, and fallback mechanisms.
    """
    
    def __init__(self, seeds_dir: str = "seeds", fallback_dir: str = "seeds/fallback"):
        """
        Initialize the prompt manager.
        
        Args:
            seeds_dir: Directory containing prompt seed files
            fallback_dir: Directory containing fallback prompt files
        """
        self.seeds_dir = Path(seeds_dir)
        self.fallback_dir = Path(fallback_dir)
        self._prompt_cache: Dict[str, Dict[str, Any]] = {}
        self._last_loaded: Dict[str, datetime] = {}
        
        # Ensure directories exist
        self.seeds_dir.mkdir(parents=True, exist_ok=True)
        self.fallback_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Initialized PromptManager with seeds_dir: {self.seeds_dir}")
    
    def _load_yaml_file(self, file_path: Path) -> Optional[Dict[str, Any]]:
        """
        Load a YAML file and return its contents.
        
        Args:
            file_path: Path to the YAML file
            
        Returns:
            Dict with YAML contents or None if loading fails
        """
        try:
            if not file_path.exists():
                logger.warning(f"YAML file not found: {file_path}")
                return None
            
            with open(file_path, 'r', encoding='utf-8') as f:
                content = yaml.safe_load(f)
                logger.debug(f"Loaded YAML file: {file_path}")
                return content
                
        except Exception as e:
            logger.error(f"Failed to load YAML file {file_path}: {e}")
            return None
    
    def _get_prompt_file_path(self, agent_name: str, use_fallback: bool = False) -> Path:
        """
        Get the file path for an agent's prompt file.
        
        Args:
            agent_name: Name of the agent
            use_fallback: Whether to use fallback directory
            
        Returns:
            Path to the prompt file
        """
        base_dir = self.fallback_dir if use_fallback else self.seeds_dir
        return base_dir / f"{agent_name}.yaml"
    
    def _load_agent_prompts(self, agent_name: str, use_fallback: bool = False) -> Optional[Dict[str, Any]]:
        """
        Load prompts for a specific agent.
        
        Args:
            agent_name: Name of the agent
            use_fallback: Whether to use fallback prompts
            
        Returns:
            Dict with agent prompts or None if loading fails
        """
        file_path = self._get_prompt_file_path(agent_name, use_fallback)
        return self._load_yaml_file(file_path)
    
    def load_agent_prompts(
        self, 
        agent_name: str, 
        use_cache: bool = True,
        force_reload: bool = False
    ) -> Tuple[str, str]:
        """
        Load system and user prompts for an agent.
        
        Args:
            agent_name: Name of the agent
            use_cache: Whether to use cached prompts
            force_reload: Whether to force reload from file
            
        Returns:
            Tuple of (system_prompt, user_prompt)
            
        Raises:
            ValueError: If prompts cannot be loaded
        """
        cache_key = f"{agent_name}_prompts"
        
        # Check cache first
        if use_cache and not force_reload and cache_key in self._prompt_cache:
            cached_data = self._prompt_cache[cache_key]
            logger.debug(f"Using cached prompts for agent: {agent_name}")
            return cached_data["system_prompt"], cached_data["user_prompt"]
        
        # Try to load from main seeds directory
        prompts_data = self._load_agent_prompts(agent_name, use_fallback=False)
        
        # If main prompts fail, try fallback
        if prompts_data is None:
            logger.warning(f"Failed to load main prompts for {agent_name}, trying fallback")
            prompts_data = self._load_agent_prompts(agent_name, use_fallback=True)
        
        # If both fail, use default prompts
        if prompts_data is None:
            logger.warning(f"Failed to load prompts for {agent_name}, using defaults")
            prompts_data = self._get_default_prompts(agent_name)
        
        # Extract system and user prompts
        system_prompt = prompts_data.get("system_prompt", "")
        user_prompt = prompts_data.get("user_prompt", "")
        
        # Validate prompts
        if not system_prompt or not user_prompt:
            raise ValueError(f"Invalid prompts for agent {agent_name}: missing system or user prompt")
        
        # Cache the prompts
        if use_cache:
            self._prompt_cache[cache_key] = {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "loaded_at": datetime.now(timezone.utc)
            }
            self._last_loaded[agent_name] = datetime.now(timezone.utc)
        
        logger.info(f"Loaded prompts for agent: {agent_name}")
        return system_prompt, user_prompt
    
    def _get_default_prompts(self, agent_name: str) -> Dict[str, str]:
        """
        Get default prompts for an agent if file loading fails.
        
        Args:
            agent_name: Name of the agent
            
        Returns:
            Dict with default prompts
        """
        default_prompts = {
            "orchestrator": {
                "system_prompt": "You are an orchestrator agent that determines which data sources to use for answering user queries.",
                "user_prompt": "Analyze the user query and determine which data sources (database tables, FAISS index, etc.) are needed to answer it."
            },
            "planner": {
                "system_prompt": "You are a planner agent that breaks down complex queries into sub-questions.",
                "user_prompt": "Break down the user query into specific sub-questions that can be answered using the available data sources."
            },
            "retrieval": {
                "system_prompt": "You are a retrieval agent that fetches relevant data from various sources.",
                "user_prompt": "Retrieve relevant data from the specified sources to answer the given question."
            },
            "answer": {
                "system_prompt": "You are an answer agent that provides accurate answers based on retrieved data.",
                "user_prompt": "Answer the question using the provided data and evidence."
            },
            "completion": {
                "system_prompt": "You are a completion agent that synthesizes final answers from multiple sources.",
                "user_prompt": "Combine the answers from different sources into a coherent final response."
            }
        }
        
        return default_prompts.get(agent_name, {
            "system_prompt": f"You are a {agent_name} agent.",
            "user_prompt": f"Process the given input as a {agent_name} agent."
        })
    
    def get_agent_prompt_info(self, agent_name: str) -> Dict[str, Any]:
        """
        Get information about an agent's prompts.
        
        Args:
            agent_name: Name of the agent
            
        Returns:
            Dict with prompt information
        """
        cache_key = f"{agent_name}_prompts"
        
        info = {
            "agent_name": agent_name,
            "cached": cache_key in self._prompt_cache,
            "last_loaded": self._last_loaded.get(agent_name),
            "main_file_exists": self._get_prompt_file_path(agent_name, False).exists(),
            "fallback_file_exists": self._get_prompt_file_path(agent_name, True).exists()
        }
        
        if cache_key in self._prompt_cache:
            cached_data = self._prompt_cache[cache_key]
            info["cached_at"] = cached_data.get("loaded_at")
            info["system_prompt_length"] = len(cached_data["system_prompt"])
            info["user_prompt_length"] = len(cached_data["user_prompt"])
        
        return info
    
    def reload_agent_prompts(self, agent_name: str) -> Tuple[str, str]:
        """
        Force reload prompts for an agent.
        
        Args:
            agent_name: Name of the agent
            
        Returns:
            Tuple of (system_prompt, user_prompt)
        """
        return self.load_agent_prompts(agent_name, use_cache=True, force_reload=True)
    
    def reload_all_prompts(self) -> Dict[str, bool]:
        """
        Reload all cached prompts.
        
        Returns:
            Dict with reload results for each agent
        """
        results = {}
        
        for agent_name in self._last_loaded.keys():
            try:
                self.reload_agent_prompts(agent_name)
                results[agent_name] = True
                logger.info(f"Reloaded prompts for agent: {agent_name}")
            except Exception as e:
                results[agent_name] = False
                logger.error(f"Failed to reload prompts for agent {agent_name}: {e}")
        
        return results
    
    def clear_cache(self) -> None:
        """Clear the prompt cache."""
        self._prompt_cache.clear()
        self._last_loaded.clear()
        logger.info("Prompt cache cleared")
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        return {
            "cached_agents": len(self._prompt_cache),
            "total_loaded": len(self._last_loaded),
            "cache_size_bytes": sum(
                len(str(data)) for data in self._prompt_cache.values()
            )
        }
    
    def list_available_agents(self) -> List[str]:
        """
        List all available agents based on prompt files.
        
        Returns:
            List of agent names
        """
        agents = set()
        
        # Check main seeds directory
        for file_path in self.seeds_dir.glob("*.yaml"):
            agents.add(file_path.stem)
        
        # Check fallback directory
        for file_path in self.fallback_dir.glob("*.yaml"):
            agents.add(file_path.stem)
        
        return sorted(list(agents))
    
    def validate_prompts(self, agent_name: str) -> Dict[str, Any]:
        """
        Validate prompts for an agent.
        
        Args:
            agent_name: Name of the agent
            
        Returns:
            Dict with validation results
        """
        validation_results = {
            "valid": True,
            "errors": [],
            "warnings": []
        }
        
        try:
            system_prompt, user_prompt = self.load_agent_prompts(agent_name)
            
            # Check prompt lengths
            if len(system_prompt) < 10:
                validation_results["warnings"].append("System prompt is very short")
            
            if len(user_prompt) < 10:
                validation_results["warnings"].append("User prompt is very short")
            
            if len(system_prompt) > 10000:
                validation_results["warnings"].append("System prompt is very long")
            
            if len(user_prompt) > 10000:
                validation_results["warnings"].append("User prompt is very long")
            
            # Check for required keywords
            required_keywords = ["user", "query", "data", "answer"]
            for keyword in required_keywords:
                if keyword.lower() not in user_prompt.lower():
                    validation_results["warnings"].append(f"User prompt may be missing keyword: {keyword}")
            
        except Exception as e:
            validation_results["valid"] = False
            validation_results["errors"].append(str(e))
        
        return validation_results
    
    def export_prompts(self, output_file: str) -> None:
        """
        Export all cached prompts to a JSON file.
        
        Args:
            output_file: Path to output JSON file
        """
        export_data = {
            "exported_at": datetime.now(timezone.utc).isoformat(),
            "prompts": {}
        }
        
        for agent_name in self._last_loaded.keys():
            try:
                system_prompt, user_prompt = self.load_agent_prompts(agent_name)
                export_data["prompts"][agent_name] = {
                    "system_prompt": system_prompt,
                    "user_prompt": user_prompt,
                    "last_loaded": self._last_loaded[agent_name].isoformat()
                }
            except Exception as e:
                logger.error(f"Failed to export prompts for agent {agent_name}: {e}")
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(export_data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Exported prompts to: {output_file}")


# Global prompt manager instance
_prompt_manager: Optional[PromptManager] = None


def get_prompt_manager() -> PromptManager:
    """Get the global prompt manager instance."""
    global _prompt_manager
    if _prompt_manager is None:
        _prompt_manager = PromptManager()
    return _prompt_manager


def set_prompt_manager(manager: PromptManager) -> None:
    """Set the global prompt manager instance."""
    global _prompt_manager
    _prompt_manager = manager


# Convenience functions
def load_agent_prompts(agent_name: str) -> Tuple[str, str]:
    """Load prompts for an agent using the global prompt manager."""
    return get_prompt_manager().load_agent_prompts(agent_name)


def reload_agent_prompts(agent_name: str) -> Tuple[str, str]:
    """Reload prompts for an agent using the global prompt manager."""
    return get_prompt_manager().reload_agent_prompts(agent_name)


# Example usage and testing
if __name__ == "__main__":
    def main():
        """Example usage of the prompt manager."""
        print("Prompt Management System")
        print("=" * 40)
        
        # Create prompt manager
        manager = PromptManager()
        
        # List available agents
        agents = manager.list_available_agents()
        print(f"Available agents: {agents}")
        
        # Load prompts for each agent
        for agent_name in agents:
            try:
                system_prompt, user_prompt = manager.load_agent_prompts(agent_name)
                print(f"\n{agent_name.upper()}:")
                print(f"  System prompt length: {len(system_prompt)}")
                print(f"  User prompt length: {len(user_prompt)}")
                
                # Validate prompts
                validation = manager.validate_prompts(agent_name)
                print(f"  Valid: {validation['valid']}")
                if validation['warnings']:
                    print(f"  Warnings: {validation['warnings']}")
                
            except Exception as e:
                print(f"\n{agent_name.upper()}: Error - {e}")
        
        # Cache statistics
        cache_stats = manager.get_cache_stats()
        print(f"\nCache Statistics:")
        print(f"  Cached agents: {cache_stats['cached_agents']}")
        print(f"  Total loaded: {cache_stats['total_loaded']}")
        print(f"  Cache size: {cache_stats['cache_size_bytes']} bytes")
        
        # Export prompts
        try:
            manager.export_prompts("exported_prompts.json")
            print(f"\nExported prompts to: exported_prompts.json")
        except Exception as e:
            print(f"\nExport failed: {e}")
    
    # Run example
    main()
