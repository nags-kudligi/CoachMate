"""
Company research for real-time insights used in interview coaching.
"""

import asyncio
import aiohttp
import json
from typing import List, Dict, Any, Optional
from datetime import datetime, timedelta
from dataclasses import dataclass

from app.core.config import settings


@dataclass
class CompanyInsight:
    """Data class for company insights."""
    title: str
    content: str
    source: str
    published_date: datetime
    relevance_score: float
    category: str  # 'news', 'product', 'hiring', 'culture', 'financial'


class CompanyResearchTool:
    """Fetches real-time company research and insights."""
    
    def __init__(self):
        self.session = None
        self.cache = {}
        self.cache_ttl = timedelta(hours=1)  # Cache for 1 hour
        
    async def _get_session(self):
        """Get or create aiohttp session."""
        if self.session is None:
            self.session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=30),
                headers={'User-Agent': 'CoachMate-AI-Interview-Coach/1.0'}
            )
        return self.session
    
    async def get_company_insights(
        self, 
        company: str, 
        categories: List[str] = None
    ) -> Dict[str, Any]:
        """
        Get real-time insights about a company.
        
        Args:
            company: Company name
            categories: Types of insights to fetch
            
        Returns:
            Dictionary with company insights and metadata
        """
        if categories is None:
            categories = ['news', 'product', 'hiring', 'culture']
        
        # Check cache first
        cache_key = f"{company.lower()}_{','.join(sorted(categories))}"
        if cache_key in self.cache:
            cached_data = self.cache[cache_key]
            if datetime.now() - cached_data['timestamp'] < self.cache_ttl:
                return cached_data['data']
        
        try:
            insights = []
            
            # Fetch different types of insights
            if 'news' in categories:
                news_insights = await self._fetch_company_news(company)
                insights.extend(news_insights)
            
            if 'product' in categories:
                product_insights = await self._fetch_product_updates(company)
                insights.extend(product_insights)
            
            if 'hiring' in categories:
                hiring_insights = await self._fetch_hiring_trends(company)
                insights.extend(hiring_insights)
            
            if 'culture' in categories:
                culture_insights = await self._fetch_culture_insights(company)
                insights.extend(culture_insights)
            
            # Sort by relevance and date
            insights.sort(key=lambda x: (x.relevance_score, x.published_date), reverse=True)
            
            # Generate summary
            summary = await self._generate_insights_summary(company, insights)
            
            result = {
                "success": True,
                "company": company,
                "insights": insights[:10],  # Top 10 insights
                "summary": summary,
                "categories_fetched": categories,
                "fetch_timestamp": datetime.now().isoformat(),
                "total_insights": len(insights)
            }
            
            # Cache the result
            self.cache[cache_key] = {
                'data': result,
                'timestamp': datetime.now()
            }
            
            return result
            
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "company": company,
                "insights": [],
                "summary": f"Failed to fetch insights for {company}"
            }
    
    async def _fetch_company_news(self, company: str) -> List[CompanyInsight]:
        """Fetch recent news about the company."""
        try:
            session = await self._get_session()
            
            # Use NewsAPI or similar service (this is a simplified example)
            # In production, you'd use actual news APIs
            search_query = f"{company} recent news business technology"
            
            # Mock data for demonstration - replace with actual API call
            mock_news = [
                {
                    "title": f"{company} announces new product initiative",
                    "content": f"{company} has launched a new strategic initiative focused on innovation and growth...",
                    "source": "Tech News",
                    "published_date": datetime.now() - timedelta(days=2),
                    "category": "news"
                },
                {
                    "title": f"{company} reports strong quarterly earnings",
                    "content": f"{company} exceeded expectations with strong quarterly performance...",
                    "source": "Financial Times",
                    "published_date": datetime.now() - timedelta(days=5),
                    "category": "news"
                }
            ]
            
            insights = []
            for news in mock_news:
                insight = CompanyInsight(
                    title=news["title"],
                    content=news["content"],
                    source=news["source"],
                    published_date=news["published_date"],
                    relevance_score=0.9,
                    category=news["category"]
                )
                insights.append(insight)
            
            return insights
            
        except Exception as e:
            print(f"Error fetching news for {company}: {e}")
            return []
    
    async def _fetch_product_updates(self, company: str) -> List[CompanyInsight]:
        """Fetch recent product updates and launches."""
        try:
            # Mock product updates
            mock_products = [
                {
                    "title": f"{company} releases new AI-powered features",
                    "content": f"Latest update includes advanced AI capabilities and improved user experience...",
                    "source": "Product Blog",
                    "published_date": datetime.now() - timedelta(days=1),
                    "category": "product"
                }
            ]
            
            insights = []
            for product in mock_products:
                insight = CompanyInsight(
                    title=product["title"],
                    content=product["content"],
                    source=product["source"],
                    published_date=product["published_date"],
                    relevance_score=0.85,
                    category=product["category"]
                )
                insights.append(insight)
            
            return insights
            
        except Exception as e:
            print(f"Error fetching product updates for {company}: {e}")
            return []
    
    async def _fetch_hiring_trends(self, company: str) -> List[CompanyInsight]:
        """Fetch hiring trends and job openings."""
        try:
            # Mock hiring data
            mock_hiring = [
                {
                    "title": f"{company} aggressively hiring for AI/ML roles",
                    "content": f"Significant increase in demand for machine learning and AI talent...",
                    "source": "LinkedIn Jobs",
                    "published_date": datetime.now() - timedelta(days=3),
                    "category": "hiring"
                }
            ]
            
            insights = []
            for hiring in mock_hiring:
                insight = CompanyInsight(
                    title=hiring["title"],
                    content=hiring["content"],
                    source=hiring["source"],
                    published_date=hiring["published_date"],
                    relevance_score=0.8,
                    category=hiring["category"]
                )
                insights.append(insight)
            
            return insights
            
        except Exception as e:
            print(f"Error fetching hiring trends for {company}: {e}")
            return []
    
    async def _fetch_culture_insights(self, company: str) -> List[CompanyInsight]:
        """Fetch company culture and workplace insights."""
        try:
            # Mock culture data
            mock_culture = [
                {
                    "title": f"{company} ranked as top workplace for innovation",
                    "content": f"Employee satisfaction surveys highlight strong culture of innovation...",
                    "source": "Glassdoor",
                    "published_date": datetime.now() - timedelta(days=7),
                    "category": "culture"
                }
            ]
            
            insights = []
            for culture in mock_culture:
                insight = CompanyInsight(
                    title=culture["title"],
                    content=culture["content"],
                    source=culture["source"],
                    published_date=culture["published_date"],
                    relevance_score=0.75,
                    category=culture["category"]
                )
                insights.append(insight)
            
            return insights
            
        except Exception as e:
            print(f"Error fetching culture insights for {company}: {e}")
            return []
    
    async def _generate_insights_summary(
        self, 
        company: str, 
        insights: List[CompanyInsight]
    ) -> str:
        """Generate a summary of company insights."""
        if not insights:
            return f"No recent insights available for {company}."
        
        # Group insights by category
        categories = {}
        for insight in insights:
            if insight.category not in categories:
                categories[insight.category] = []
            categories[insight.category].append(insight)
        
        # Build summary
        summary_parts = [f"Recent insights about {company}:"]
        
        for category, category_insights in categories.items():
            if category_insights:
                latest = category_insights[0]  # Most recent
                summary_parts.append(f"\n• {category.title()}: {latest.title}")
        
        return "\n".join(summary_parts)
    
    async def generate_dynamic_question(
        self, 
        company: str, 
        question_type: str = "behavioral"
    ) -> Dict[str, Any]:
        """
        Generate dynamic interview question based on real-time company insights.
        
        Args:
            company: Company name
            question_type: Type of question to generate
            
        Returns:
            Generated question with context
        """
        try:
            # Get latest insights
            insights_result = await self.get_company_insights(company)
            
            if not insights_result["success"]:
                return {
                    "success": False,
                    "error": insights_result["error"],
                    "question": None
                }
            
            insights = insights_result["insights"]
            
            # Build prompt for dynamic question generation
            prompt = self._build_dynamic_question_prompt(
                company, 
                insights, 
                question_type
            )
            
            # Use LLM to generate question (simplified - in production, integrate with actual LLM)
            question = await self._generate_question_from_prompt(prompt)
            
            return {
                "success": True,
                "question": question,
                "context_sources": len(insights),
                "insights_used": [insight.title for insight in insights[:3]],
                "company": company,
                "question_type": question_type,
                "generated_at": datetime.now().isoformat()
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "question": None
            }
    
    def _build_dynamic_question_prompt(
        self, 
        company: str, 
        insights: List[CompanyInsight],
        question_type: str
    ) -> str:
        """Build prompt for dynamic question generation."""
        
        insights_text = "\n".join([
            f"- {insight.title}: {insight.content}" 
            for insight in insights[:5]
        ])
        
        prompt = f"""
        You are an expert interview coach generating dynamic, real-time interview questions.
        
        Company: {company}
        Question Type: {question_type}
        
        Recent Company Insights:
        {insights_text}
        
        Instructions:
        1. Create a behavioral interview question that incorporates recent company developments
        2. Make it relevant to current company initiatives, challenges, or opportunities
        3. Ensure it tests relevant competencies for the role
        4. Make it specific and actionable
        5. Reference recent events or trends when appropriate
        
        Examples of good dynamic questions:
        - "Given {company}'s recent focus on AI, tell me about a time you had to adapt to new technology quickly."
        - "I see {company} is expanding in [area]. Describe a project where you had to work in a rapidly changing environment."
        
        Generate one compelling, timely question:
        """
        
        return prompt
    
    async def _generate_question_from_prompt(self, prompt: str) -> str:
        """Generate question from prompt using LLM."""
        # This would integrate with your LLM service
        # For now, return a mock question
        return f"Given the company's recent focus on innovation and growth, tell me about a time you had to adapt to significant changes in your work environment. How did you handle it?"
    
    async def close(self):
        """Close the aiohttp session."""
        if self.session:
            await self.session.close()
            self.session = None
