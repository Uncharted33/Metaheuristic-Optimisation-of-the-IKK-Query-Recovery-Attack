# Import SMTP connections parameters from config.py
from config import Config

# Import Enum QueryDistribution
from ikk.distribution import QueryDistribution

# smtplib library is used to make a connection to an external SMTP server
import smtplib

# MIMEText and MIMEMultipart are used to define the body of an email
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

# Class SendMail is used to send emails with status updates using a connection to an external SMTP server
class SendMail:

    # Method send_mail sends an email containing specific simulation parameters/results to a specific email address
    def send_mail(self, simulation_name, parameters):
        config = Config()
        s = smtplib.SMTP(host=config.hostname, port=config.port)
        s.starttls()
        s.login(config.username, config.password)
        message = MIMEMultipart("alternative")
        message["Subject"] = (
            "Your test "
            + str(simulation_name)
            + " ran succesfully on server: "
            + str(parameters["ip"])
        )
        message["From"] = config.sender_email
        message["To"] = config.receiver_email

        text = self.format_results_report(parameters)

        message.attach(MIMEText(text, "plain"))
        s.sendmail(config.sender_email, config.receiver_email, message.as_string())
        s.quit()

    # Method test_connection is used to test the SMTP connection before starting the simulation
    def test_connection(self):
        config = Config()
        try:
            s = smtplib.SMTP(host=config.hostname, port=config.port)
            s.starttls()
            s.login(config.username, config.password)
            s.quit()
            return True
        except:
            return False

    # Method send_error sends an error that occurred during Runtime
    def send_error(self, simulation_name, error, ip):
        config = Config()
        s = smtplib.SMTP(host=config.hostname, port=config.port)
        s.starttls()
        s.login(config.username, config.password)
        message = MIMEMultipart("alternative")
        message["Subject"] = (
            "Your test " + str(simulation_name) + " failed on server: " + str(ip)
        )
        message["From"] = config.sender_email
        message["To"] = config.receiver_email
        text = str(error)
        message.attach(MIMEText(text, "plain"))
        s.sendmail(config.sender_email, config.receiver_email, message.as_string())
        s.quit()

    def format_results_report(self, results: dict, title: str = "Optimization Results") -> str:
        """
        Turn a nested dict of results into a nicely formatted text report.

        - Top‐level keys become section headers.
        - If a value is itself a dict, its items are listed as sub‐bullets.
        - Otherwise it’s shown as a single bullet.
        """
        lines = []
        lines.append(title)
        lines.append("=" * len(title))
        for section, data in results.items():
            # Section header
            lines.append(f"\n{section}")
            lines.append("-" * len(section))
            # Section body
            if isinstance(data, dict):
                for key, val in data.items():
                    if isinstance(val, dict):
                        lines.append(f"{key}:")
                        for subk, subv in val.items():
                            lines.append(f"  • {subk}: {subv}")
                    else:
                        lines.append(f"• {key}: {val}")
            else:
                lines.append(f"• {data}")
        return "\n".join(lines)