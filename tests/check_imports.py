"""Import every TFOpt, processing and config module without parent checkouts."""
import importlib
import pkgutil
import tfopt, processing, config, config_loader

def main():
    modules=[]
    for package in (tfopt,processing,config):
        for module in pkgutil.walk_packages(package.__path__,package.__name__+'.'):
            if not module.name.endswith('__main__'):
                importlib.import_module(module.name);modules.append(module.name)
    print(f'Imported {len(modules)} modules independently')
if __name__=='__main__':
    main()
