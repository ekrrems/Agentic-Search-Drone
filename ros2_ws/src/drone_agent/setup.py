from setuptools import setup

package_name = "drone_agent"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="ekremserdarozturk",
    maintainer_email="ekremserdarozturk@hotmail.com",
    description="LLM agent that flies the drone through the skill API (Ollama tool calling)",
    license="MIT",
    tests_require=["pytest"],
    entry_points={"console_scripts": ["agent_cli = drone_agent.cli:main"]},
)
