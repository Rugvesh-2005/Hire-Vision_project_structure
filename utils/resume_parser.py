import PyPDF2
import docx
import re
from collections import defaultdict

class ResumeParser:
    def __init__(self):
        self.skill_keywords = {
            'programming': ['python', 'java', 'javascript', 'c++', 'c#', 'ruby', 'go', 'rust', 'php', 'swift'],
            'web': ['html', 'css', 'react', 'angular', 'vue', 'node.js', 'django', 'flask', 'spring'],
            'database': ['sql', 'mysql', 'postgresql', 'mongodb', 'redis', 'oracle'],
            'cloud': ['aws', 'azure', 'gcp', 'docker', 'kubernetes', 'terraform'],
            'ai_ml': ['machine learning', 'deep learning', 'nlp', 'computer vision', 'tensorflow', 'pytorch'],
            'data': ['pandas', 'numpy', 'spark', 'hadoop', 'tableau', 'power bi'],
            'tools': ['git', 'jenkins', 'jira', 'confluence', 'slack']
        }
        
    def parse_resume(self, filepath):
        """Parse resume file and extract information"""
        text = self._extract_text(filepath)
        
        resume_data = {
            'skills': self._extract_skills(text),
            'experience': self._extract_experience(text),
            'education': self._extract_education(text),
            'projects': self._extract_projects(text),
            'contact': self._extract_contact(text),
            'summary': self._extract_summary(text)
        }
        
        return resume_data
    
    def _extract_text(self, filepath):
        """Extract text from PDF or DOCX"""
        if filepath.endswith('.pdf'):
            return self._extract_from_pdf(filepath)
        elif filepath.endswith('.docx'):
            return self._extract_from_docx(filepath)
        else:
            raise ValueError("Unsupported file format")
    
    def _extract_from_pdf(self, filepath):
        """Extract text from PDF"""
        text = ""
        with open(filepath, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            for page in pdf_reader.pages:
                text += page.extract_text() + "\n"
        return text
    
    def _extract_from_docx(self, filepath):
        """Extract text from DOCX"""
        doc = docx.Document(filepath)
        text = "\n".join([paragraph.text for paragraph in doc.paragraphs])
        return text
    
    def _extract_skills(self, text):
        """Extract skills from resume text"""
        text_lower = text.lower()
        skills = []
        
        for category, skill_list in self.skill_keywords.items():
            for skill in skill_list:
                if skill in text_lower:
                    skills.append(skill)
        
        # Remove duplicates
        return list(set(skills))
    
    def _extract_experience(self, text):
        """Extract work experience"""
        experience = []
        
        # Look for experience section patterns
        experience_patterns = [
            r'(?i)(?:work|experience|employment)[\s\S]*?(?=education|skill|project|$)',
            r'(?i)(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[\s\S]*?(?:present|\d{4})[\s\S]*?(?=\n\n)'
        ]
        
        for pattern in experience_patterns:
            matches = re.finditer(pattern, text)
            for match in matches:
                exp_text = match.group(0)
                
                # Extract company and duration
                company_match = re.search(r'(?i)(?:at|,)\s*([A-Z][A-Za-z\s&]+)(?:\s|$)', exp_text)
                duration_match = re.search(r'(\w+\s*\d{4})\s*[-–]\s*(present|\w+\s*\d{4})', exp_text)
                
                if company_match or duration_match:
                    experience.append({
                        'text': exp_text[:200],  # First 200 chars
                        'company': company_match.group(1) if company_match else 'Unknown',
                        'duration': duration_match.group(0) if duration_match else 'Unknown'
                    })
        
        return experience
    
    def _extract_education(self, text):
        """Extract education information"""
        education = []
        
        education_patterns = [
            r'(?i)(?:education|academic)[\s\S]*?(?=experience|skill|project|$)',
            r'(?i)(?:b\.?(?:s|a|tech|sc)|m\.?(?:s|a|tech|sc)|ph\.?d|bachelor|master)[\s\S]*?(?=\n\n)'
        ]
        
        for pattern in education_patterns:
            matches = re.finditer(pattern, text)
            for match in matches:
                edu_text = match.group(0)
                
                # Extract degree and institution
                degree_match = re.search(r'(?i)(b\.?(?:s|a|tech|sc)|m\.?(?:s|a|tech|sc)|ph\.?d|bachelor|master)[\s\S]*?(?:in|of)\s*([A-Za-z\s]+)', edu_text)
                institution_match = re.search(r'(?:at|,|\n)\s*([A-Z][A-Za-z\s&]+(?:University|College|Institute))', edu_text)
                
                if degree_match or institution_match:
                    education.append({
                        'text': edu_text[:200],
                        'degree': degree_match.group(0) if degree_match else 'Unknown',
                        'institution': institution_match.group(1) if institution_match else 'Unknown'
                    })
        
        return education
    
    def _extract_projects(self, text):
        """Extract projects"""
        projects = []
        
        project_patterns = [
            r'(?i)(?:project|portfolio)[\s\S]*?(?=education|skill|experience|$)',
            r'Project:\s*(.*?)(?=\n\n|$)'
        ]
        
        for pattern in project_patterns:
            matches = re.finditer(pattern, text, re.DOTALL)
            for match in matches:
                project_text = match.group(0)
                if len(project_text) > 50:  # Meaningful content
                    projects.append({
                        'description': project_text[:300]  # First 300 chars
                    })
        
        return projects
    
    def _extract_contact(self, text):
        """Extract contact information"""
        contact = {}
        
        # Email
        email_match = re.search(r'[\w\.-]+@[\w\.-]+\.\w+', text)
        if email_match:
            contact['email'] = email_match.group(0)
        
        # Phone
        phone_match = re.search(r'(\+\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}', text)
        if phone_match:
            contact['phone'] = phone_match.group(0)
        
        # LinkedIn
        linkedin_match = re.search(r'linkedin\.com/in/[\w-]+', text)
        if linkedin_match:
            contact['linkedin'] = linkedin_match.group(0)
        
        return contact
    
    def _extract_summary(self, text):
        """Extract summary/objective"""
        summary_patterns = [
            r'(?i)(?:summary|objective|about)[\s\S]*?(?=experience|education|skill|$)',
            r'^[\s\S]*?(?=\n\n\s*(?:experience|education|skill))'
        ]
        
        for pattern in summary_patterns:
            match = re.search(pattern, text, re.DOTALL)
            if match and len(match.group(0)) > 50:
                return match.group(0)[:500]  # First 500 chars
        
        return text[:300]  # Fallback to first 300 chars