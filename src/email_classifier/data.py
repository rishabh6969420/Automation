"""Curated email training dataset, sample inbox, and text preprocessing utilities."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

import pandas as pd

CATEGORIES: tuple[str, ...] = ("Spam", "Important", "Academic", "Personal")


@dataclass(frozen=True)
class RawEmail:
    """Structured representation of an input email."""

    subject: str
    body: str
    sender: str = ""
    category: str = ""
    received_at: str = ""
    uid: str = ""
    sender_email: str = ""
    sender_name: str = ""
    is_subscription: bool = False
    unsubscribe_url: str = ""
    unsubscribe_mailto: str = ""
    one_click_unsubscribe: bool = False


def clean_text(text: str) -> str:
    """Normalize whitespace and strip control characters from email text."""
    if not text:
        return ""
    cleaned = re.sub(r"[\r\n\t]+", " ", text)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def compose_email_text(subject: str, body: str, sender: str = "") -> str:
    """Combine subject, sender hints, and body into weighted feature text for TF-IDF."""
    clean_subject = clean_text(subject)
    clean_body = clean_text(body)
    clean_sender = clean_text(sender)

    # Repeat subject once to reflect its higher signal in email classification.
    parts = []
    if clean_subject:
        parts.append(f"subject {clean_subject} {clean_subject}")
    if clean_sender:
        parts.append(f"sender {clean_sender}")
    if clean_body:
        parts.append(clean_body)
    return " ".join(parts).strip()


def parse_raw_email(raw_text: str) -> RawEmail:
    """Parse pasted raw email text (headers + body) or plain text into a RawEmail."""
    text = raw_text.strip()
    if not text:
        return RawEmail(subject="", body="", sender="")

    lines = text.splitlines()
    subject = ""
    sender = ""
    body_start = 0

    for idx, line in enumerate(lines[:10]):
        lower = line.lower()
        if lower.startswith("subject:"):
            subject = line.split(":", 1)[1].strip()
            body_start = max(body_start, idx + 1)
        elif lower.startswith("from:"):
            sender = line.split(":", 1)[1].strip()
            body_start = max(body_start, idx + 1)
        elif line.strip() == "" and (subject or sender):
            body_start = idx + 1
            break

    body = "\n".join(lines[body_start:]).strip() if (subject or sender) else text
    if not subject and body:
        first_line = body.splitlines()[0].strip()
        subject = first_line[:80] if len(first_line) > 80 else first_line
    return RawEmail(subject=subject, body=body, sender=sender)


_TRAINING_RECORDS: list[tuple[str, str, str, str]] = [
    # --- SPAM (30 examples) ---
    (
        "CONGRATULATIONS! You Won a $1,000 Gift Card!",
        "rewards@promo-winner-now.com",
        "Claim your free $1,000 retail gift card today! Click the verification link within 2 hours to redeem your cash prize. No purchase necessary, limited spots left!",
        "Spam",
    ),
    (
        "URGENT: Claim your unclaimed lottery payout now",
        "payout@mega-draw-intl.biz",
        "Your email address was randomly selected in our international sweepstakes for $500,000 USD. Send your bank details and processing fee to release your funds immediately.",
        "Spam",
    ),
    (
        "Lose 20 lbs in 7 days with this miracle pill",
        "deals@slimfast-offers.co",
        "Doctors hate this secret weight loss formula! Order today and get 80% discount plus free shipping. Act now before supplies run out!",
        "Spam",
    ),
    (
        "Make $5,000/week working from home effortlessly",
        "cash@easy-remote-income.net",
        "Earn passive income online with zero experience required. Buy our starter kit now for $49 and start making thousands every single week!",
        "Spam",
    ),
    (
        "Your crypto wallet has 2.4 BTC waiting!",
        "alert@airdrop-claim-btc.xyz",
        "Connect your wallet immediately to claim your bonus Bitcoin airdrop before the timer expires tonight. Verify your seed phrase on our portal.",
        "Spam",
    ),
    (
        "FLASH SALE: Luxury watches 90% OFF today only",
        "sales@replica-luxury-mart.com",
        "Designer watches at unbelievable clearance prices! Buy one get two free. Use promo code MEGA90 at checkout. Unsubscribe here.",
        "Spam",
    ),
    (
        "Final Notice: Your package delivery requires $2.99 fee",
        "tracking@parcel-redelivery-info.com",
        "We could not deliver your parcel because of an unpaid customs charge. Click this link and enter your credit card number to schedule redelivery.",
        "Spam",
    ),
    (
        "Hot singles in your area want to chat tonight",
        "matches@flirtzone-dating.club",
        "You have 14 unread messages from local singles waiting for you. Create your free VIP profile right now to view private photos!",
        "Spam",
    ),
    (
        "Pre-approved $50,000 loan with zero credit check!",
        "loans@fastcash-approve.org",
        "Bad credit? No problem! Get instant cash deposited in 15 minutes with zero paperwork. Apply via this exclusive promotional link today.",
        "Spam",
    ),
    (
        "Free iPhone 16 Pro Tester Program - Confirm Shipping",
        "promo@gadget-testers-hub.com",
        "You have been chosen to receive a brand new iPhone 16 Pro for free! Just complete a quick 30-second survey and pay $1.95 shipping.",
        "Spam",
    ),
    (
        "RE: Secret investment opportunity doubling your money",
        "broker@fx-signals-vip.io",
        "Guaranteed 300% ROI in 48 hours using our automated forex trading bot. Deposit $250 minimum today to unlock millionaire status!",
        "Spam",
    ),
    (
        "Boost your website to #1 on Google overnight",
        "seo@backlink-blast-pro.com",
        "Buy 10,000 high-authority backlinks for just $29! Guaranteed top rankings and unlimited traffic to your business website.",
        "Spam",
    ),
    (
        "WARNING: Your streaming subscription payment failed - click to win bonus",
        "billing@stream-renew-promo.net",
        "Update your card details now to avoid suspension and unlock 6 months of free premium channels plus a mystery bonus gift!",
        "Spam",
    ),
    (
        "Exclusive Casino Bonus: 500 Free Spins Waiting!",
        "vip@lucky-jackpot-spin.com",
        "Spin the wheel and win real cash jackpots tonight! Claim your 500% deposit match bonus before midnight. Gambling promo offer.",
        "Spam",
    ),
    (
        "Cheap prescription meds without doctor visit",
        "pharmacy@discount-rx-online.biz",
        "Order generic medications online at 75% off pharmacy prices. Discreet worldwide delivery with no prescription needed.",
        "Spam",
    ),
    (
        "You inherited $3.2 Million from a distant relative",
        "barrister@estate-claims-office.org",
        "Confidential inheritance notice: please reply with your full name, phone number, and passport copy so we can transfer the bequest.",
        "Spam",
    ),
    (
        "Limited Offer: Refinance your mortgage at 1.9% APR",
        "offers@rate-slashers-usa.com",
        "Lock in historic low rates before Friday! Click to compare quotes from top lenders and save $700 per month automatically.",
        "Spam",
    ),
    (
        "Claim your complimentary airline miles voucher",
        "rewards@skyfly-giveaway.info",
        "Thank you for flying! Complete our 2-minute customer feedback poll to receive 50,000 bonus travel miles instantly.",
        "Spam",
    ),
    (
        "Grow 10,000 Instagram followers in 24 hours",
        "growth@social-boost-viral.com",
        "Real active followers and likes at rock-bottom prices. Boost your influencer brand today with our instant delivery packages!",
        "Spam",
    ),
    (
        "Alert: Unclaimed tax rebate of $1,420.00 ready",
        "refund@tax-rebate-portal.info",
        "Click the secure button below to enter your SSN and debit card to receive your government stimulus rebate within 24 hours.",
        "Spam",
    ),
    (
        "Black Friday Blowout: 95% Off Electronics!",
        "newsletter@mega-deals-daily.com",
        "Crazy clearance prices on laptops, TVs, and headphones! Shop the flash sale right now before stock sells out. Click to unsubscribe.",
        "Spam",
    ),
    (
        "Your computer is infected with 5 viruses!",
        "support@pc-shield-cleaner.xyz",
        "Critical malware detected! Download our antivirus cleaner immediately and purchase a license key for $39.99 to protect your files.",
        "Spam",
    ),
    (
        "Secret trick banks don't want you to know",
        "finance@wealth-hackers-club.com",
        "Eliminate all credit card debt legally in 30 days! Watch this free presentation and buy our blueprint for $19.99.",
        "Spam",
    ),
    (
        "FREE Solar Panels installed on your roof!",
        "green@solar-subsidy-deals.net",
        "Government solar giveaway in your zip code! Enter your phone number now for a zero-cost installation estimate.",
        "Spam",
    ),
    (
        "Win a brand new Tesla Model 3 - Enter Now!",
        "sweepstakes@dreamcar-raffle.com",
        "One lucky subscriber will drive away in a new electric car this Friday. Click to confirm your free raffle ticket!",
        "Spam",
    ),
    # --- IMPORTANT (30 examples) ---
    (
        "Security Alert: New sign-in from unrecognized device",
        "security@accounts.google.com",
        "We detected a new sign-in to your primary account from a Windows device in Frankfurt. If this was not you, reset your password and review active sessions immediately.",
        "Important",
    ),
    (
        "Action Required: Production database CPU at 98%",
        "alerts@pagerduty.com",
        "Incident #4821 triggered: Primary PostgreSQL cluster CPU utilization exceeded 95% for 10 minutes. On-call engineer response required immediately.",
        "Important",
    ),
    (
        "Offer Letter & Onboarding Documents - Action Required by Friday",
        "hr@acme-corp.com",
        "Congratulations! Attached is your formal employment offer letter. Please sign the NDA, tax forms, and background check authorization by Friday 5:00 PM.",
        "Important",
    ),
    (
        "Invoice #INV-2026-0914 Overdue Notice",
        "billing@cloudvendor.com",
        "Your monthly cloud infrastructure invoice of $1,240.00 is past due. Please process payment within 48 hours to prevent service interruption.",
        "Important",
    ),
    (
        "Your flight LH402 departure time has changed",
        "notifications@lufthansa.com",
        "Important travel update: Flight LH402 to Munich now departs at 14:20 from Terminal 2, Gate B14. Check-in closes 60 minutes prior to departure.",
        "Important",
    ),
    (
        "URGENT: Q4 Budget Approval Meeting Moved to 10:00 AM Today",
        "director@company.com",
        "Please bring the updated quarterly forecast slides and headcount sheet. The CFO needs our final sign-off before noon today.",
        "Important",
    ),
    (
        "Bank Alert: Large wire transfer of $4,500 authorized",
        "alerts@chasebank.com",
        "A wire transfer of $4,500.00 was initiated from your checking account ending in 4821. Call our fraud desk immediately if you did not authorize this transaction.",
        "Important",
    ),
    (
        "Two-Factor Authentication Verification Code: 849201",
        "noreply@github.com",
        "Your GitHub 2FA verification code is 849201. It expires in 10 minutes. Never share this code with anyone.",
        "Important",
    ),
    (
        "Medical Appointment Confirmation: Dr. Patel tomorrow at 9:30 AM",
        "appointments@cityclinic.org",
        "Reminder: You have a cardiology follow-up scheduled tomorrow at 9:30 AM. Please fast for 8 hours before your blood draw and bring your insurance card.",
        "Important",
    ),
    (
        "Contract Renewal & Legal Review Deadline Tomorrow",
        "legal@partnerfirm.com",
        "Please review the redlined Master Services Agreement attached. We need signed execution pages returned by 3:00 PM tomorrow to avoid a lapse in coverage.",
        "Important",
    ),
    (
        "Passport Renewal Application - Missing Document",
        "consular@gov-services.gov",
        "Your passport renewal application is on hold because the proof of residence scan was unreadable. Upload a clear PDF within 7 business days.",
        "Important",
    ),
    (
        "Final Interview Scheduled: Senior Software Engineer",
        "recruiting@techstartup.io",
        "Your panel interview is confirmed for Thursday at 2:00 PM EST via Zoom. Please review the system design prompt and confirm your attendance.",
        "Important",
    ),
    (
        "Lease Renewal Notice & Rent Adjustment",
        "management@oakridgeapartments.com",
        "Your current apartment lease expires on the 30th of next month. Please submit your renewal decision or 30-day notice via the resident portal by Monday.",
        "Important",
    ),
    (
        "Critical Vulnerability Patch Required for Production API",
        "secops@company.com",
        "CVE-2026-1102 affects our authentication middleware. Upgrade dependency to v4.2.1 and redeploy production services before end of day.",
        "Important",
    ),
    (
        "Tax Filing Deadline Reminder: Quarterly Estimated Payment",
        "cpa@taxadvisors.com",
        "Your Q3 estimated tax payment voucher is ready for review. Please approve the electronic withdrawal before the 15th to avoid late penalties.",
        "Important",
    ),
    (
        "Credit Card Statement Ready - Minimum Payment Due May 18",
        "statements@capitalone.com",
        "Your monthly statement balance is $1,842.19. Please ensure your payment is submitted by the due date to maintain good standing.",
        "Important",
    ),
    (
        "Client Escalation: Checkout Bug Blocking Enterprise Order",
        "support-lead@company.com",
        "Enterprise customer reports 500 error on checkout API during annual renewal. Engineering triage call starts in 15 minutes.",
        "Important",
    ),
    (
        "Insurance Policy Renewal Confirmation Required",
        "policy@healthguard.com",
        "Your annual health insurance coverage requires plan confirmation by Friday. Log into the member portal to verify dependents and billing.",
        "Important",
    ),
    (
        "PR #342 Blocked: Failing CI Checks on Release Branch",
        "ci@company.com",
        "Release v2.8.0 cannot deploy until integration tests pass on branch release/2.8. Please investigate the failing auth middleware test.",
        "Important",
    ),
    (
        "Utility Shutoff Warning: Electric Bill Past Due",
        "billing@metroelectric.com",
        "Our records show an unpaid balance of $186.40. Submit payment within 5 days to avoid disconnection fees.",
        "Important",
    ),
    (
        "Board Deck Review - Comments Needed by EOD",
        "ceo@company.com",
        "Please review slides 8 through 14 on product revenue metrics and leave comments before 6:00 PM today ahead of tomorrow's board meeting.",
        "Important",
    ),
    (
        "Your domain ssl-cert expires in 3 days",
        "alerts@cloudflare.com",
        "Automatic renewal failed for api.example.com. Update DNS verification records immediately to avoid HTTPS downtime.",
        "Important",
    ),
    (
        "Payroll Submission Cutoff Tonight at 8:00 PM",
        "payroll@company.com",
        "Managers must approve all contractor timesheets and expense reimbursements before 8:00 PM today so direct deposits process on time.",
        "Important",
    ),
    (
        "Warranty Claim Approved - Return Label Attached",
        "support@dell.com",
        "Your laptop repair ticket #88412 is approved. Print the prepaid shipping label and drop off the package within 10 days.",
        "Important",
    ),
    (
        "Direct Deposit Failed: Update Bank Routing Info",
        "hr-ops@company.com",
        "Your recent payroll direct deposit was returned by the receiving bank. Please verify your routing and account numbers in Workday today.",
        "Important",
    ),
    # --- ACADEMIC (30 examples) ---
    (
        "CS 401 Assignment 3 Submission Deadline Extended to Sunday",
        "prof.miller@university.edu",
        "Due to the campus network outage yesterday, the deadline for Machine Learning Homework 3 on Canvas is extended to Sunday at 11:59 PM.",
        "Academic",
    ),
    (
        "Midterm Exam Room Change & Study Guide Posted",
        "registrar@stateuniversity.edu",
        "The Data Structures midterm exam has been moved to Lecture Hall B302 on Thursday at 10:00 AM. Bring a student ID and two pencils. Practice solutions are on Moodle.",
        "Academic",
    ),
    (
        "Thesis Advisor Meeting Notes & Literature Review Feedback",
        "dr.chen@cs.mit.edu",
        "I reviewed your Chapter 2 draft on transformer interpretability. Please expand the ablation study section and cite the 2025 ICML paper before our Thursday lab meeting.",
        "Academic",
    ),
    (
        "Grade Posted: STAT 310 Final Project",
        "notifications@canvas.edu",
        "Your instructor has released grades and rubric feedback for Final Project Report in STAT 310. Log in to Canvas to view your score.",
        "Academic",
    ),
    (
        "Invitation to Peer Review: IEEE Transactions Manuscript",
        "editor@ieee-journal.org",
        "We invite you to serve as a reviewer for manuscript #TPAMI-2026-0419 titled 'Sparse Attention for Time-Series Forecasting'. Please submit your review within 21 days.",
        "Academic",
    ),
    (
        "Fall Semester Course Registration Window Opens Monday",
        "advising@university.edu",
        "Academic advising reminder: Your enrollment appointment begins Monday at 8:00 AM. Meet with your faculty advisor to lift any prerequisite holds before registering.",
        "Academic",
    ),
    (
        "Research Lab Seminar: Prof. Nair on Causal Inference",
        "seminars@ai-lab.edu",
        "Join our weekly departmental colloquium this Wednesday at 4:00 PM in Room 410. Refreshments will be served; PhD and MS students are encouraged to attend.",
        "Academic",
    ),
    (
        "Scholarship Application Update: Graduate Fellowship",
        "finaid@university.edu",
        "Your departmental merit fellowship application has advanced to the finalist round. Please upload an updated unofficial transcript and one faculty recommendation letter.",
        "Academic",
    ),
    (
        "TA Office Hours Rescheduled for Finals Week",
        "ta-team@university.edu",
        "Teaching assistant office hours for Algorithms CS302 will be held Tuesday and Wednesday from 2:00 PM to 5:00 PM in the Engineering Library.",
        "Academic",
    ),
    (
        "Library Hold Ready for Pickup: Deep Learning Foundations",
        "library@university.edu",
        "Your requested textbook is available at the Main Circulation Desk. Please bring your university ID to check it out within 5 days.",
        "Academic",
    ),
    (
        "Conference Paper Acceptance Notification - NeurIPS Workshop",
        "chairs@workshop-conf.org",
        "Congratulations! Your submission 'Efficient Pruning of Tabular Ensembles' has been accepted for poster presentation. Camera-ready PDF is due next Friday.",
        "Academic",
    ),
    (
        "IRB Ethics Approval Granted for User Study Protocol",
        "irb@research.edu",
        "The Institutional Review Board has approved protocol #2026-884 for your human-computer interaction survey. You may now begin participant recruitment.",
        "Academic",
    ),
    (
        "Group Project Milestone 2: GitHub Repo & Presentation Slides",
        "teammate@university.edu",
        "Hey everyone, I pushed the confusion matrix plots for our NLP class project. Let's meet in the library study room at 6 PM to rehearse our 10-minute presentation.",
        "Academic",
    ),
    (
        "Campus Career Fair & Grad School Expo Next Week",
        "careers@university.edu",
        "Meet engineering recruiters and graduate admissions advisors at the Student Union Ballroom on Tuesday. Bring printed resumes and student ID.",
        "Academic",
    ),
    (
        "Syllabus Updated for BIO 204 Lab Section",
        "instructor@university.edu",
        "Please download the revised lab manual for next week's microscopy experiment. Remember to complete the pre-lab quiz on Blackboard before Tuesday morning.",
        "Academic",
    ),
    (
        "PhD Qualifying Exam Schedule Confirmed",
        "gradschool@university.edu",
        "Your oral qualifying exam committee will convene on May 14 at 1:30 PM in Science Building Room 205. Submit your written research proposal 7 days prior.",
        "Academic",
    ),
    (
        "Tuitions & Bursar Statement Available for Spring Term",
        "bursar@university.edu",
        "Your spring semester tuition statement and scholarship credit adjustments are now posted in the student portal.",
        "Academic",
    ),
    (
        "Summer Research Internship (REU) Application Received",
        "reu@nsf-center.edu",
        "Thank you for applying to the Undergraduate Research Experience in Computational Biology. Decisions will be announced by March 15.",
        "Academic",
    ),
    (
        "Lab Equipment Training Mandatory Before Friday",
        "labsafety@university.edu",
        "All graduate researchers using the cleanroom must complete the annual safety quiz and laser training module before badge access is renewed.",
        "Academic",
    ),
    (
        "Lecture Recording & Slides Uploaded: Week 7 Optimization",
        "prof.zhao@university.edu",
        "Today's lecture video on convex optimization and gradient descent proofs is now available under Modules on Canvas.",
        "Academic",
    ),
    (
        "Peer Feedback Due for Capstone Design Draft",
        "capstone@engineering.edu",
        "Remember to submit constructive reviews for your two assigned capstone teams by midnight Thursday via Gradescope.",
        "Academic",
    ),
    (
        "Honors Thesis Defense Announcement",
        "honors@university.edu",
        "You are invited to attend the senior honors thesis defenses in Economics this Friday morning in Auditorium 101.",
        "Academic",
    ),
    (
        "Math 221 Quiz 4 Solutions and Extra Credit Problem",
        "prof.davis@university.edu",
        "I posted the worked solutions for Quiz 4 along with an optional bonus proof problem worth 5 extra points on the midterm.",
        "Academic",
    ),
    (
        "Academic Integrity & Citation Workshop Reminder",
        "writingcenter@university.edu",
        "Need help formatting APA or BibTeX citations for your term paper? Drop by the Writing Center tomorrow afternoon.",
        "Academic",
    ),
    (
        "Study Group Tonight for Organic Chemistry Exam",
        "classmate@university.edu",
        "We booked room 3B in the science library from 7 PM to 9 PM to go over reaction mechanisms and past exam papers.",
        "Academic",
    ),
    # --- PERSONAL (30 examples) ---
    (
        "Dinner this Saturday at the new Thai place?",
        "maya.lin@gmail.com",
        "Hey! Are you free Saturday around 7 PM? Alex and I are planning to try that new Thai restaurant downtown and would love for you to join us.",
        "Personal",
    ),
    (
        "Happy Birthday!! Hope you have an amazing day!",
        "mom@familymail.com",
        "Happy birthday sweetheart! Dad and I sent a small package that should arrive tomorrow. Call us tonight when you get off work so we can catch up!",
        "Personal",
    ),
    (
        "Weekend hiking trip photos & carpool plan",
        "daniel.k@yahoo.com",
        "Here is the shared Google Photos album from our Yosemite hike! Also, let me know if you want to ride together for next month's camping trip.",
        "Personal",
    ),
    (
        "Book club pick for next month",
        "sarah.books@gmail.com",
        "We voted on Project Hail Mary for next month's book club! Hosting at my apartment on the 22nd with snacks and coffee.",
        "Personal",
    ),
    (
        "Thanksgiving travel dates & guest room",
        "sister@gmail.com",
        "Just checking when you are booking your train tickets for Thanksgiving weekend. I cleared out the guest bedroom for you and Leo.",
        "Personal",
    ),
    (
        "Soccer pickup game moved to Sunday morning",
        "carlos.m@hotmail.com",
        "Hey team, the park fields are wet today so let's play Sunday at 10 AM instead. Bring a white and a dark jersey!",
        "Personal",
    ),
    (
        "Recipe for Grandma's banana bread",
        "aunt.helen@gmail.com",
        "You asked for the banana bread recipe last weekend! Remember to use three very ripe bananas and bake at 350F for 55 minutes. Love you!",
        "Personal",
    ),
    (
        "Coffee catch-up next week?",
        "priya.s@gmail.com",
        "Long time no see! I'm back in town Tuesday through Thursday. Want to grab coffee near the park and catch up on life?",
        "Personal",
    ),
    (
        "Wedding Save the Date - Elena & Marcus",
        "elena.marcus@gmail.com",
        "We are getting married on September 12! Formal invitations will follow soon, just wanted to share the date early with close friends and family.",
        "Personal",
    ),
    (
        "Gym buddy tomorrow evening?",
        "jake.r@gmail.com",
        "Heading to the climbing gym around 6:30 PM tomorrow. Let me know if you want to belay and grab tacos afterward!",
        "Personal",
    ),
    (
        "Concert tickets transferred to your account",
        "sam.t@gmail.com",
        "Just sent over your two tickets for Saturday's indie show. Doors open at 7:30 PM, let's meet outside the main entrance.",
        "Personal",
    ),
    (
        "Dog sitting next weekend - thank you!",
        "neighbor.tom@gmail.com",
        "Thanks again for watching Buddy while we visit my parents! I left his leash, treats, and feeding schedule on the kitchen counter.",
        "Personal",
    ),
    (
        "Movie night at our place Friday?",
        "nina.p@gmail.com",
        "Thinking of ordering pizza and watching a couple of classic sci-fi movies this Friday night. Bring board games if you feel like it!",
        "Personal",
    ),
    (
        "Housewarming party invite!",
        "kevin.w@gmail.com",
        "We finally unpacked all the boxes! Come over next Saturday afternoon for barbecue on the patio and check out the new place.",
        "Personal",
    ),
    (
        "Check out this funny video of our cat",
        "partner@gmail.com",
        "Milo figured out how to open the pantry door again. Attached the clip, made me laugh all morning!",
        "Personal",
    ),
    (
        "Guitar jam session this Sunday",
        "liam.music@gmail.com",
        "Bringing my acoustic guitar and amp over around 3 PM Sunday. Let me know which songs you want to practice.",
        "Personal",
    ),
    (
        "Road trip playlist suggestions",
        "chloe.b@gmail.com",
        "Added you as a collaborator on our road trip Spotify playlist! Drop your favorite driving songs before we leave Friday.",
        "Personal",
    ),
    (
        "Mom's surprise 60th party planning",
        "brother.dan@gmail.com",
        "Keep this secret! Thinking of booking a private dining room for Mom's birthday next month. What dishes should we pick for the menu?",
        "Personal",
    ),
    (
        "Returning your camping tent this week",
        "chris.h@gmail.com",
        "Thanks for lending me your tent and sleeping pad! Cleaned and dried everything out, can I drop it by your place Wednesday?",
        "Personal",
    ),
    (
        "Sunday brunch at Cafe Luna?",
        "olivia.g@gmail.com",
        "Craving pancakes and iced lattes! Want to meet at Cafe Luna around 11 AM this Sunday?",
        "Personal",
    ),
    (
        "Happy Anniversary!",
        "dad@familymail.com",
        "Thinking of you both on your anniversary! Hope you have a wonderful dinner tonight celebrating together.",
        "Personal",
    ),
    (
        "Video call tonight at 8?",
        "bestie.mia@gmail.com",
        "Miss you! Are you free for a quick FaceTime tonight around 8 PM? Need to tell you everything about my new apartment.",
        "Personal",
    ),
    (
        "Beach day plan for Memorial Day",
        "tyler.m@gmail.com",
        "Bringing the cooler, umbrellas, and volleyball to Santa Cruz on Monday. Let me know who is bringing snacks!",
        "Personal",
    ),
    (
        "Got you a souvenir from Tokyo!",
        "hana.k@gmail.com",
        "Just landed back home! Picked up matcha snacks and a cool keychain for you in Kyoto. Let's hang out this weekend.",
        "Personal",
    ),
    (
        "Board game marathon Saturday afternoon",
        "ben.s@gmail.com",
        "Setting up Catan and Wingspan at 2 PM Saturday. Snacks and sodas are on me, bring your competitive spirit!",
        "Personal",
    ),
]


SAMPLE_EMAILS: list[RawEmail] = [
    RawEmail(
        subject="Security Alert: Unauthorized sign-in attempt blocked",
        sender="security@accounts.google.com",
        body=(
            "We blocked a sign-in attempt to your account from an unrecognized Linux device "
            "at 02:14 UTC. Please review your recent security activity and change your password "
            "immediately if you do not recognize this login. Enable hardware 2FA to protect your account."
        ),
        category="Important",
    ),
    RawEmail(
        subject="CS 502 Machine Learning Midterm & Project Submission Deadline",
        sender="prof.kulkarni@university.edu",
        body=(
            "Reminder that the CS 502 midterm exam is scheduled for this Friday at 10:00 AM in Hall 204. "
            "Additionally, your group project milestone report must be uploaded to Canvas by Sunday 11:59 PM. "
            "TA office hours have been extended tomorrow afternoon for last-minute questions."
        ),
        category="Academic",
    ),
    RawEmail(
        subject="CONGRATULATIONS! Claim Your $1,000 Amazon Gift Card NOW!",
        sender="rewards@winner-prize-hub.xyz",
        body=(
            "You have been selected as today's lucky winner! Click our verification link within 60 minutes "
            "to claim your FREE $1,000 gift card and 500 bonus reward points. Enter your credit card for $1 "
            "shipping verification. Act fast before this limited offer expires!"
        ),
        category="Spam",
    ),
    RawEmail(
        subject="Dinner & board games this Saturday night?",
        sender="maya.lin@gmail.com",
        body=(
            "Hey! Are you free this Saturday around 7 PM? Alex and I are ordering Thai food and playing "
            "Catan at our apartment. Let me know if you want to come by and bring any snacks you like!"
        ),
        category="Personal",
    ),
    RawEmail(
        subject="Invoice #INV-9042 Overdue - Action Required Within 48 Hours",
        sender="billing@cloudinfra.io",
        body=(
            "Your monthly cloud hosting invoice of $890.00 is currently 7 days past due. "
            "Please update your payment method and settle the balance within 48 hours to avoid "
            "automated suspension of your production instances."
        ),
        category="Important",
    ),
    RawEmail(
        subject="Thesis Draft Feedback & Thursday Advisor Meeting",
        sender="dr.ramirez@cs.stanford.edu",
        body=(
            "I finished reading section 3 of your master's thesis on TF-IDF document clustering. "
            "The experimental results look promising, though we should add an ablation table and "
            "refine the baseline citations before next week's submission. Let's meet Thursday at 3 PM."
        ),
        category="Academic",
    ),
    RawEmail(
        subject="URGENT: Your crypto wallet needs verification for 1.8 BTC airdrop",
        sender="airdrop@btc-claim-bonus.info",
        body=(
            "Connect your wallet right now to claim 1.8 BTC before the smart contract window closes tonight! "
            "Guaranteed payout for early users. Verify your recovery phrase immediately."
        ),
        category="Spam",
    ),
    RawEmail(
        subject="Flight photos from our weekend road trip!",
        sender="daniel.k@yahoo.com",
        body=(
            "Hey! I uploaded all the photos from our coastal road trip to the shared album. "
            "Also Mom asked if we're doing Sunday brunch together next week—let me know what time works!"
        ),
        category="Personal",
    ),
]


def get_training_dataframe(extra_records: Iterable[RawEmail] | None = None) -> pd.DataFrame:
    """Return the labeled training dataset as a pandas DataFrame."""
    rows = [
        {
            "subject": subject,
            "sender": sender,
            "body": body,
            "category": category,
            "text": compose_email_text(subject=subject, body=body, sender=sender),
        }
        for subject, sender, body, category in _TRAINING_RECORDS
    ]
    if extra_records:
        for email in extra_records:
            if email.category in CATEGORIES:
                rows.append(
                    {
                        "subject": email.subject,
                        "sender": email.sender,
                        "body": email.body,
                        "category": email.category,
                        "text": compose_email_text(
                            subject=email.subject, body=email.body, sender=email.sender
                        ),
                    }
                )
    return pd.DataFrame(rows)
